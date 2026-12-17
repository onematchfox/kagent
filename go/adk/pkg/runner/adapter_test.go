package runner_test

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"slices"
	"sync/atomic"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
	adkagent "google.golang.org/adk/v2/agent"
	adkmodel "google.golang.org/adk/v2/model"
	adkplugin "google.golang.org/adk/v2/plugin"
	adkrunner "google.golang.org/adk/v2/runner"
	adksession "google.golang.org/adk/v2/session"
	adktool "google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/functiontool"
	"google.golang.org/genai"

	"github.com/kagent-dev/kagent/go/adk/pkg/controllerclient"
	"github.com/kagent-dev/kagent/go/adk/pkg/runner"
	configv1 "github.com/kagent-dev/kagent/go/api/gen/kagent/config/v1"
)

// Inspect the model request rather than the configured flag, so the tool must
// actually reach the agent.
func TestShareLinkAvailability(t *testing.T) {
	t.Setenv("OPENAI_API_KEY", "test-key")
	enabled := &configv1.ADKRuntimeConfig{BuiltinTools: &configv1.BuiltinToolsConfig{EnableShareLink: true}}
	scenarios := []struct {
		name         string
		runtime      *configv1.ADKRuntimeConfig
		noController bool
		want         bool
	}{
		{name: "Given omitted built-in tools, when the agent calls its model, assert that create_share_link is absent", runtime: &configv1.ADKRuntimeConfig{}, want: false},
		{name: "Given enable_share_link, when the agent calls its model, assert that create_share_link is offered", runtime: enabled, want: true},
		{name: "Given enable_share_link without a controller client, when the agent calls its model, assert that create_share_link is absent", runtime: enabled, noController: true, want: false},
	}
	for _, scenario := range scenarios {
		t.Run(scenario.name, func(t *testing.T) {
			requests := make(chan []string, 1)
			model := newToolNameRecordingModel(t, requests)
			var controller *controllerclient.Client
			if !scenario.noController {
				var err error
				controller, err = controllerclient.New(controllerclient.Config{APIURL: "http://127.0.0.1:1"})
				require.NoError(t, err)
				defer func() { _ = controller.Close() }()
			}
			config := &configv1.ADKConfig{Runtime: scenario.runtime, Agent: testAgent(model.URL)}
			runnerConfig, err := runner.CreateRunnerConfig(t.Context(), config, nil, "test", nil, controller, runner.Extensions{})
			require.NoError(t, err)
			runOnce(t, runnerConfig)

			select {
			case names := <-requests:
				require.Equal(t, scenario.want, slices.Contains(names, "create_share_link"))
			case <-time.After(time.Second):
				t.Fatal("agent completed without a model request")
			}
		})
	}
}

func TestExtensionsReachTheAgent(t *testing.T) {
	t.Setenv("OPENAI_API_KEY", "test-key")
	requests := make(chan []string, 1)
	model := newToolNameRecordingModel(t, requests)
	tool, err := functiontool.New(functiontool.Config{Name: "custom_tool", Description: "A tool the runtime image adds."},
		func(adkagent.Context, struct{}) (map[string]any, error) { return nil, nil })
	require.NoError(t, err)
	var pluginCalls atomic.Int32
	plugin, err := adkplugin.New(adkplugin.Config{
		Name: "custom_plugin",
		BeforeModelCallback: func(adkagent.Context, *adkmodel.LLMRequest) (*adkmodel.LLMResponse, error) {
			pluginCalls.Add(1)
			return nil, nil
		},
	})
	require.NoError(t, err)

	config := &configv1.ADKConfig{Runtime: &configv1.ADKRuntimeConfig{}, Agent: testAgent(model.URL)}
	runnerConfig, err := runner.CreateRunnerConfig(t.Context(), config, nil, "test", nil, nil,
		runner.Extensions{Tools: []adktool.Tool{tool}, Plugins: []*adkplugin.Plugin{plugin}})
	require.NoError(t, err)
	runOnce(t, runnerConfig)

	select {
	case names := <-requests:
		require.Contains(t, names, "custom_tool")
	case <-time.After(time.Second):
		t.Fatal("agent completed without a model request")
	}
	require.Equal(t, int32(1), pluginCalls.Load())
}

func testAgent(modelURL string) *configv1.ADKAgentConfig {
	return &configv1.ADKAgentConfig{
		Model:  &configv1.ADKModelConfig{Model: "test", Provider: &configv1.ADKModelConfig_Openai{Openai: &configv1.ADKOpenAI{BaseUrl: modelURL}}},
		Stream: new(false),
	}
}

func runOnce(t *testing.T, runnerConfig adkrunner.Config) {
	t.Helper()
	r, err := adkrunner.New(runnerConfig)
	require.NoError(t, err)
	sess, err := runnerConfig.SessionService.Create(t.Context(), &adksession.CreateRequest{AppName: runnerConfig.AppName, UserID: "user"})
	require.NoError(t, err)
	for _, err := range r.Run(t.Context(), "user", sess.Session.ID(), genai.NewContentFromText("hello", "user"), adkagent.RunConfig{}) {
		require.NoError(t, err)
	}
}

// newToolNameRecordingModel is an OpenAI chat completions server that sends
// the tool names of each request to requests and answers without a tool call.
func newToolNameRecordingModel(t *testing.T, requests chan<- []string) *httptest.Server {
	t.Helper()
	model := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var request struct {
			Tools []struct {
				Function struct {
					Name string `json:"name"`
				} `json:"function"`
			} `json:"tools"`
		}
		if err := json.NewDecoder(r.Body).Decode(&request); err != nil {
			t.Errorf("decode model request: %v", err)
			http.Error(w, "invalid request", http.StatusBadRequest)
			return
		}
		var names []string
		for _, tool := range request.Tools {
			names = append(names, tool.Function.Name)
		}
		requests <- names
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"id":"test","object":"chat.completion","model":"test","choices":[{"index":0,"message":{"role":"assistant","content":"done"},"finish_reason":"stop"}]}`))
	}))
	t.Cleanup(model.Close)
	return model
}
