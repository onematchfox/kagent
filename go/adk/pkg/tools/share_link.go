package tools

import (
	"fmt"
	"net/url"
	"strings"

	adkagent "google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/functiontool"

	"github.com/kagent-dev/kagent/go/adk/pkg/controllerclient"
	apiv1 "github.com/kagent-dev/kagent/go/api/gen/kagent/api/v1"
)

const createShareLinkDescription = "Creates a read-only link to this conversation that any signed-in user " +
	"can open. Each call creates a new link; earlier links stay valid."

// NewCreateShareLinkTool creates create_share_link, which shares the Session
// this runtime serves. The share is created as the runtime's Actor and owned
// by the Session's creator.
func NewCreateShareLinkTool(controller *controllerclient.Client, identityPath, baseURL string) (tool.Tool, error) {
	return functiontool.New(functiontool.Config{
		Name:        "create_share_link",
		Description: createShareLinkDescription,
	}, func(ctx adkagent.Context, _ struct{}) (map[string]any, error) {
		sessionID, err := controllerclient.RuntimeSessionID(identityPath)
		if err != nil {
			return nil, fmt.Errorf("create_share_link: %w", err)
		}
		callContext, cancel := controller.ActorCallContext(ctx)
		defer cancel()
		response, err := controller.SessionService().CreateSessionShare(callContext, &apiv1.CreateSessionShareRequest{SessionId: sessionID})
		if err != nil {
			return nil, fmt.Errorf("create_share_link: %w", err)
		}
		return map[string]any{"url": shareLinkURL(baseURL, sessionID, response.GetToken())}, nil
	})
}

// shareLinkURL returns the UI's read-only view of a shared Session.
func shareLinkURL(baseURL, sessionID, token string) string {
	return strings.TrimSuffix(baseURL, "/") + "/shared/agent/" + url.PathEscape(sessionID) + "/" + url.PathEscape(token)
}
