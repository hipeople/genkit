// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
// SPDX-License-Identifier: Apache-2.0

package ai

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"maps"
	"slices"
	"strings"
	"sync/atomic"
	"time"

	"github.com/firebase/genkit/go/core"
	"github.com/firebase/genkit/go/internal/base"
	"go.opentelemetry.io/otel"
	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/metric"
	semconv "go.opentelemetry.io/otel/semconv/v1.41.0"
	"go.opentelemetry.io/otel/semconv/v1.41.0/genaiconv"
	"go.opentelemetry.io/otel/trace"
)

// Model and tool spans follow the OpenTelemetry GenAI semantic conventions, so observability backends read their
// models, token usage and, when captured, their messages.

var (
	genaiMeter       = otel.Meter("github.com/firebase/genkit/go/ai")
	genaiDuration, _ = genaiconv.NewClientOperationDuration(genaiMeter, metric.WithExplicitBucketBoundaries(
		0.01, 0.02, 0.04, 0.08, 0.16, 0.32, 0.64, 1.28, 2.56, 5.12, 10.24, 20.48, 40.96, 81.92))
	genaiTokens, _ = genaiconv.NewClientTokenUsage(genaiMeter, metric.WithExplicitBucketBoundaries(
		1, 4, 16, 64, 256, 1024, 4096, 16384, 65536, 262144, 1048576, 4194304, 16777216, 67108864))

	captureContent atomic.Bool

	// promptNameKey carries the name of the prompt a model call executes, for its span
	promptNameKey = base.NewContextKey[string]()
)

// SetCaptureContent sets whether GenAI spans carry their content: a model call's system instructions, input and output
// messages, and a tool call's arguments and result. It's off by default, as content often holds personal data and the
// conventions make capturing it opt-in.
func SetCaptureContent(on bool) {
	captureContent.Store(on)
}

// CaptureContent reports whether GenAI spans carry their content, see [SetCaptureContent].
func CaptureContent() bool {
	return captureContent.Load()
}

// providerAndModel splits a model's name into its plugin, the provider it's called through, and the provider's model
func providerAndModel(name string) (string, string) {
	provider, model, ok := strings.Cut(name, "/")
	if !ok {
		return "", name
	}

	return provider, model
}

// genaiTelemetry names and tags a model's span as a chat operation and records its duration and token usage
func genaiTelemetry(name string) ModelMiddleware {
	provider, model := providerAndModel(name)

	return func(fn ModelFunc) ModelFunc {
		return func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
			span := trace.SpanFromContext(ctx)
			span.SetName(string(genaiconv.OperationNameChat) + " " + model)
			span.SetAttributes(
				semconv.GenAIOperationNameChat,
				semconv.GenAIProviderNameKey.String(provider),
				semconv.GenAIRequestModel(model),
			)
			if prompt := promptNameKey.FromContext(ctx); prompt != "" {
				span.SetAttributes(semconv.GenAIPromptName(prompt))
			}
			if CaptureContent() {
				system, input := semconvMessages(req.Messages)
				span.SetAttributes(
					attribute.KeyValue{Key: semconv.GenAISystemInstructionsKey, Value: ContentValue(system)},
					attribute.KeyValue{Key: semconv.GenAIInputMessagesKey, Value: ContentValue(input)},
				)
			}

			start := time.Now()
			resp, err := fn(ctx, req, cb)

			attrs := []attribute.KeyValue{genaiDuration.AttrRequestModel(model)}
			if err != nil {
				attrs = append(attrs, semconv.ErrorTypeKey.String(errorType(err)))
				span.SetAttributes(semconv.ErrorTypeKey.String(errorType(err)))
			}
			genaiDuration.Record(ctx, time.Since(start).Seconds(), genaiconv.OperationNameChat, genaiconv.ProviderNameAttr(provider), attrs...)

			if err != nil {
				return nil, err
			}

			if resp.Usage != nil {
				span.SetAttributes(semconv.GenAIUsageInputTokens(resp.Usage.InputTokens), semconv.GenAIUsageOutputTokens(resp.Usage.OutputTokens))
				if resp.Usage.ThoughtsTokens > 0 {
					span.SetAttributes(semconv.GenAIUsageReasoningOutputTokens(resp.Usage.ThoughtsTokens))
				}
				if resp.Usage.CachedContentTokens > 0 {
					span.SetAttributes(semconv.GenAIUsageCacheReadInputTokens(resp.Usage.CachedContentTokens))
				}
				genaiTokens.Record(ctx, int64(resp.Usage.InputTokens), genaiconv.OperationNameChat, genaiconv.ProviderNameAttr(provider), genaiconv.TokenTypeInput, genaiTokens.AttrRequestModel(model))
				genaiTokens.Record(ctx, int64(resp.Usage.OutputTokens), genaiconv.OperationNameChat, genaiconv.ProviderNameAttr(provider), genaiconv.TokenTypeOutput, genaiTokens.AttrRequestModel(model))
			}

			reason := finishReason(resp)
			span.SetAttributes(semconv.GenAIResponseFinishReasons(reason))
			if CaptureContent() && resp.Message != nil {
				output := semconvMessage(resp.Message)
				output["finish_reason"] = reason
				span.SetAttributes(attribute.KeyValue{Key: semconv.GenAIOutputMessagesKey, Value: ContentValue([]map[string]any{output})})
			}

			return resp, nil
		}
	}
}

// genaiToolSpan names and tags a tool's span as an execute_tool operation, and its arguments when messages are captured
func genaiToolSpan(ctx context.Context, name, description string, input any) trace.Span {
	span := trace.SpanFromContext(ctx)
	span.SetName(string(genaiconv.OperationNameExecuteTool) + " " + name)
	span.SetAttributes(
		semconv.GenAIOperationNameExecuteTool,
		semconv.GenAIToolName(name),
		semconv.GenAIToolDescription(description),
		semconv.GenAIToolTypeKey.String("function"),
	)
	if CaptureContent() {
		span.SetAttributes(attribute.KeyValue{Key: semconv.GenAIToolCallArgumentsKey, Value: ContentValue(input)})
	}

	return span
}

// endGenAIToolSpan tags a tool's span with its result when messages are captured
func endGenAIToolSpan(span trace.Span, resp *MultipartToolResponse) {
	if CaptureContent() && resp != nil {
		span.SetAttributes(attribute.KeyValue{Key: semconv.GenAIToolCallResultKey, Value: ContentValue(resp.Output)})
	}
}

// errorType is a failure's low-cardinality class: genkit's status, or _OTHER
func errorType(err error) string {
	var genkitErr *core.GenkitError
	if errors.As(err, &genkitErr) && genkitErr.Status != "" {
		return string(genkitErr.Status)
	}

	return "_OTHER"
}

// finishReason is a response's finish reason in the conventions' words
func finishReason(resp *ModelResponse) string {
	if resp.Message != nil && len(resp.ToolRequests()) > 0 {
		return "tool_call"
	}

	switch resp.FinishReason {
	case FinishReasonStop:
		return "stop"
	case FinishReasonLength:
		return "length"
	case FinishReasonBlocked:
		return "content_filter"
	case "":
		return string(FinishReasonUnknown)
	default:
		return string(resp.FinishReason)
	}
}

// semconvMessages splits genkit messages into the conventions' system instructions and input messages
func semconvMessages(messages []*Message) ([]map[string]any, []map[string]any) {
	var system, input []map[string]any
	for _, message := range messages {
		if message == nil {
			continue
		}

		if message.Role == RoleSystem {
			system = append(system, semconvParts(message.Content)...)
			continue
		}

		input = append(input, semconvMessage(message))
	}

	return system, input
}

func semconvMessage(message *Message) map[string]any {
	role := string(message.Role)
	if message.Role == RoleModel {
		role = "assistant"
	}

	return map[string]any{"role": role, "parts": semconvParts(message.Content)}
}

// semconvParts are a message's parts in the conventions' shape, leaving out inline media
func semconvParts(content []*Part) []map[string]any {
	parts := make([]map[string]any, 0, len(content))
	for _, part := range content {
		switch {
		case part == nil:
		case part.IsReasoning():
			parts = append(parts, map[string]any{"type": "reasoning", "content": part.Text})
		case part.IsText(), part.IsData():
			parts = append(parts, map[string]any{"type": "text", "content": part.Text})
		case part.IsToolRequest():
			parts = append(parts, map[string]any{"type": "tool_call", "id": part.ToolRequest.Ref, "name": part.ToolRequest.Name, "arguments": part.ToolRequest.Input})
		case part.IsToolResponse():
			parts = append(parts, map[string]any{"type": "tool_call_response", "id": part.ToolResponse.Ref, "response": part.ToolResponse.Output})
		case part.IsMedia() && !strings.HasPrefix(part.Text, "data:"):
			modality, _, _ := strings.Cut(part.ContentType, "/")
			parts = append(parts, map[string]any{"type": "uri", "mime_type": part.ContentType, "uri": part.Text, "modality": modality})
		}
	}

	return parts
}

// ContentValue is v as the structured value the conventions record content as, maps and arrays rather than a JSON
// string, by way of v's JSON. A map leaves out its null properties.
func ContentValue(v any) attribute.Value {
	b, err := json.Marshal(v)
	if err != nil {
		return attribute.Value{}
	}

	decoder := json.NewDecoder(bytes.NewReader(b))
	decoder.UseNumber()

	var decoded any
	if err := decoder.Decode(&decoded); err != nil {
		return attribute.Value{}
	}

	return jsonValue(decoded)
}

func jsonValue(v any) attribute.Value {
	switch v := v.(type) {
	case map[string]any:
		kvs := make([]attribute.KeyValue, 0, len(v))
		for _, key := range slices.Sorted(maps.Keys(v)) {
			if v[key] != nil {
				kvs = append(kvs, attribute.KeyValue{Key: attribute.Key(key), Value: jsonValue(v[key])})
			}
		}
		return attribute.MapValue(kvs...)
	case []any:
		values := make([]attribute.Value, 0, len(v))
		for _, element := range v {
			values = append(values, jsonValue(element))
		}
		return attribute.SliceValue(values...)
	case string:
		return attribute.StringValue(v)
	case bool:
		return attribute.BoolValue(v)
	case json.Number:
		if i, err := v.Int64(); err == nil {
			return attribute.Int64Value(i)
		}
		f, _ := v.Float64()
		return attribute.Float64Value(f)
	default:
		return attribute.Value{}
	}
}
