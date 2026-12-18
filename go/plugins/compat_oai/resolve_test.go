// Copyright 2025 Google LLC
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

package compat_oai_test

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/firebase/genkit/go/ai"
	"github.com/firebase/genkit/go/genkit"
	"github.com/firebase/genkit/go/plugins/compat_oai"
	"github.com/openai/openai-go/option"
)

func TestResolvedModelSupports(t *testing.T) {
	tests := []struct {
		name     string
		supports *ai.ModelSupports
		want     string
	}{
		{name: "default drops the output schema", want: "json_object"},
		{name: "constrained sends the output schema", supports: &ai.ModelSupports{Constrained: ai.ConstrainedSupportNoTools}, want: "json_schema"},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var body map[string]any
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
					t.Error(err)
				}
				w.Header().Set("Content-Type", "application/json")
				_, _ = io.WriteString(w, `{"id":"1","object":"chat.completion","created":0,"model":"m","choices":[{"index":0,"finish_reason":"stop","message":{"role":"assistant","content":"{\"answer\":\"ok\"}"}}]}`)
			}))
			defer server.Close()

			ctx := context.Background()
			plugin := &compat_oai.OpenAICompatible{
				Provider: "test",
				Opts:     []option.RequestOption{option.WithAPIKey("test"), option.WithBaseURL(server.URL + "/")},
				Supports: tt.supports,
			}
			g := genkit.Init(ctx, genkit.WithPlugins(plugin))

			type answer struct {
				Answer string `json:"answer"`
			}
			if _, _, err := genkit.GenerateData[answer](ctx, g, ai.WithModelName("test/some-model"), ai.WithPrompt("hi")); err != nil {
				t.Fatal(err)
			}

			format, _ := body["response_format"].(map[string]any)
			if format["type"] != tt.want {
				t.Errorf("response_format = %v, want type %s", body["response_format"], tt.want)
			}
		})
	}
}
