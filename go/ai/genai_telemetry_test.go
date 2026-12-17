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
	"context"
	"encoding/json"
	"testing"

	"github.com/firebase/genkit/go/core"
	"github.com/firebase/genkit/go/core/tracing"
	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"
)

func TestGenAITelemetry(t *testing.T) {
	recorder := tracetest.NewSpanRecorder()
	tracing.TracerProvider().RegisterSpanProcessor(recorder)
	SetCaptureContent(true)
	t.Cleanup(func() {
		tracing.TracerProvider().UnregisterSpanProcessor(recorder)
		SetCaptureContent(false)
	})

	m := NewModel("test-plugin/test-model", &ModelOptions{Supports: &ModelSupports{Tools: true, SystemRole: true, Multiturn: true}},
		func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
			return &ModelResponse{
				Message:      NewModelMessage(NewToolRequestPart(&ToolRequest{Name: "lookup", Ref: "call1", Input: map[string]any{"q": "x"}})),
				FinishReason: FinishReasonStop,
				Usage:        &GenerationUsage{InputTokens: 10, OutputTokens: 5, ThoughtsTokens: 3},
			}, nil
		})
	flow := core.NewFlow("testFlow", func(ctx context.Context, _ struct{}) (*ModelResponse, error) {
		return m.Generate(ctx, &ModelRequest{Messages: []*Message{NewSystemTextMessage("Be brief."), NewUserTextMessage("Hi")}}, nil)
	})
	if _, err := flow.Run(context.Background(), struct{}{}); err != nil {
		t.Fatal(err)
	}

	lookup := NewTool("lookup", "Looks things up", func(ctx *ToolContext, in struct{ Q string }) (string, error) { return "found", nil })
	if _, err := lookup.RunRaw(context.Background(), map[string]any{"Q": "x"}); err != nil {
		t.Fatal(err)
	}

	spans := map[string]map[attribute.Key]attribute.Value{}
	for _, span := range recorder.Ended() {
		attrs := map[attribute.Key]attribute.Value{}
		for _, kv := range span.Attributes() {
			attrs[kv.Key] = kv.Value
		}
		spans[span.Name()] = attrs
	}

	chat, ok := spans["chat test-model"]
	if !ok {
		t.Fatalf("no chat span in %v", recorder.Ended())
	}
	for key, want := range map[attribute.Key]string{
		"gen_ai.operation.name":                "chat",
		"gen_ai.provider.name":                 "test-plugin",
		"gen_ai.request.model":                 "test-model",
		"gen_ai.workflow.name":                 "testFlow",
		"gen_ai.usage.input_tokens":            "10",
		"gen_ai.usage.output_tokens":           "5",
		"gen_ai.usage.reasoning.output_tokens": "3",
		"gen_ai.response.finish_reasons":       `["tool_call"]`,
		"gen_ai.system_instructions":           `[{"content":"Be brief.","type":"text"}]`,
		"gen_ai.input.messages":                `[{"parts":[{"content":"Hi","type":"text"}],"role":"user"}]`,
		"gen_ai.output.messages":               `[{"finish_reason":"tool_call","parts":[{"arguments":{"q":"x"},"id":"call1","name":"lookup","type":"tool_call"}],"role":"assistant"}]`,
	} {
		if got := emit(chat[key]); got != want {
			t.Errorf("chat %s = %q, want %q", key, got, want)
		}
	}

	workflow, ok := spans["invoke_workflow testFlow"]
	if !ok {
		t.Fatalf("no invoke_workflow span in %v", recorder.Ended())
	}
	if got := workflow["gen_ai.operation.name"].Emit(); got != "invoke_workflow" {
		t.Errorf("workflow gen_ai.operation.name = %q", got)
	}

	tool, ok := spans["execute_tool lookup"]
	if !ok {
		t.Fatalf("no execute_tool span in %v", recorder.Ended())
	}
	for key, want := range map[attribute.Key]string{
		"gen_ai.operation.name":      "execute_tool",
		"gen_ai.tool.name":           "lookup",
		"gen_ai.tool.call.arguments": `{"Q":"x"}`,
		"gen_ai.tool.call.result":    "found",
	} {
		if got := emit(tool[key]); got != want {
			t.Errorf("tool %s = %q, want %q", key, got, want)
		}
	}
}

// emit is a value as text, a structured one as the JSON it was made from
func emit(v attribute.Value) string {
	if v.Type() != attribute.MAP && v.Type() != attribute.SLICE {
		return v.Emit()
	}

	b, _ := json.Marshal(plain(v))
	return string(b)
}

func plain(v attribute.Value) any {
	switch v.Type() {
	case attribute.MAP:
		m := map[string]any{}
		for _, kv := range v.AsMap() {
			m[string(kv.Key)] = plain(kv.Value)
		}
		return m
	case attribute.SLICE:
		s := []any{}
		for _, element := range v.AsSlice() {
			s = append(s, plain(element))
		}
		return s
	default:
		return v.AsInterface()
	}
}
