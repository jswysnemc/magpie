package gateway

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/yetone/magpie/internal/provider"
)

// openReasoningStream is a Responses stream as Vercel AI Gateway serves a
// reasoning model (deepseek/deepseek-v4.1-flash-1214): its reasoning comes
// in OpenResponses' response.reasoning.delta / .done events, with the item's
// text in a reasoning_text content part and its summary empty.
var openReasoningStream = []string{
	`{"type":"response.created","sequence_number":0,"response":{"id":"gen_1","object":"response","status":"in_progress","model":"deepseek/deepseek-v4.1-flash-1214","output":[]}}`,
	`{"type":"response.in_progress","sequence_number":1,"response":{"id":"gen_1","object":"response","status":"in_progress","model":"deepseek/deepseek-v4.1-flash-1214","output":[]}}`,
	`{"type":"response.output_item.added","sequence_number":2,"output_index":0,"item":{"type":"reasoning","id":"rs_1","summary":[]}}`,
	`{"type":"response.reasoning.delta","sequence_number":3,"item_id":"rs_1","output_index":0,"content_index":0,"delta":"Let me"}`,
	`{"type":"response.reasoning.delta","sequence_number":4,"item_id":"rs_1","output_index":0,"content_index":0,"delta":" compute 2+2."}`,
	`{"type":"response.reasoning.done","sequence_number":5,"item_id":"rs_1","output_index":0,"content_index":0,"text":"Let me compute 2+2."}`,
	`{"type":"response.output_item.done","sequence_number":6,"output_index":0,"item":{"type":"reasoning","id":"rs_1","summary":[],"content":[{"type":"reasoning_text","text":"Let me compute 2+2."}]}}`,
	`{"type":"response.output_item.added","sequence_number":7,"output_index":1,"item":{"type":"message","id":"msg_1","role":"assistant","status":"in_progress","content":[]}}`,
	`{"type":"response.output_text.delta","sequence_number":8,"item_id":"msg_1","output_index":1,"content_index":0,"delta":"4"}`,
	`{"type":"response.output_item.done","sequence_number":9,"output_index":1,"item":{"type":"message","id":"msg_1","role":"assistant","status":"completed","content":[{"type":"output_text","text":"4"}]}}`,
	`{"type":"response.completed","sequence_number":10,"response":{"id":"gen_1","object":"response","status":"completed","model":"deepseek/deepseek-v4.1-flash-1214","output":[{"type":"reasoning","id":"rs_1","summary":[],"content":[{"type":"reasoning_text","text":"Let me compute 2+2."}]},{"type":"message","id":"msg_1","role":"assistant","status":"completed","content":[{"type":"output_text","text":"4"}]}],"usage":{"input_tokens":10,"output_tokens":12,"total_tokens":22,"output_tokens_details":{"reasoning_tokens":8}}}}`,
}

// openReasoningSSE is openReasoningStream as the SSE frames an upstream
// writes: each event named by its event: line as well as by its type.
func openReasoningSSE() string {
	var frames []string
	for _, data := range openReasoningStream {
		var ev struct {
			Type string `json:"type"`
		}
		if err := json.Unmarshal([]byte(data), &ev); err != nil {
			panic(err)
		}
		frames = append(frames, "event: "+ev.Type+"\ndata: "+data)
	}
	return sse(frames...)
}

// openReasoningUpstream serves openReasoningSSE, and the model list a
// provider's catalog asks for.
func openReasoningUpstream(t *testing.T) {
	t.Helper()
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if strings.HasSuffix(r.URL.Path, "/models") {
			io.WriteString(w, `{"models":[{"slug":"deepseek-v4.1-flash-1214","visibility":"list"}]}`)
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		io.WriteString(w, openReasoningSSE())
	}))
	t.Cleanup(up.Close)
	if err := provider.Save(provider.Provider{ID: "vercel", Name: "Vercel AI Gateway", Key: "k",
		Models: []string{"deepseek-v4.1-flash-1214"}, Responses: up.URL + "/v1"}); err != nil {
		t.Fatal(err)
	}
}

// A Chat Completions client on a Responses upstream that streams reasoning
// as OpenResponses' response.reasoning.delta events gets that reasoning as
// delta.reasoning_content: the decoder reads the OpenResponses names as the
// thinking they are, and the Chat encoder writes them as Chat knows them.
func TestOpenResponsesReasoningDeltaReachesChatClient(t *testing.T) {
	fresh(t)
	openReasoningUpstream(t)
	body := `{"model":"vercel/deepseek-v4.1-flash-1214","stream":true,"messages":[{"role":"user","content":"2+2?"}]}`
	code, out := postChatTo(New().Handler(), body)
	if code != 200 {
		t.Fatalf("%d %s", code, out)
	}
	var think, text strings.Builder
	for _, ln := range strings.Split(out, "\n") {
		data, ok := strings.CutPrefix(strings.TrimSpace(ln), "data: ")
		if !ok || data == "[DONE]" {
			continue
		}
		var c struct {
			Choices []struct {
				Delta struct {
					Content          string `json:"content"`
					ReasoningContent string `json:"reasoning_content"`
				} `json:"delta"`
			} `json:"choices"`
		}
		if json.Unmarshal([]byte(data), &c) != nil {
			continue
		}
		for _, ch := range c.Choices {
			think.WriteString(ch.Delta.ReasoningContent)
			text.WriteString(ch.Delta.Content)
		}
	}
	if think.String() != "Let me compute 2+2." {
		t.Errorf("reasoning_content %q, want %q\n%s", think.String(), "Let me compute 2+2.", out)
	}
	if text.String() != "4" {
		t.Errorf("content %q, want %q", text.String(), "4")
	}
}

// A Responses client on the same upstream, relayed as it came, gets the
// reasoning in the events a Responses reader knows: each
// response.reasoning.delta / .done line arrives as
// response.reasoning_summary_text.delta / .done, with summary_index in
// place of content_index, so the text streams instead of being dropped
// outside the reader's event enum.
func TestOpenResponsesReasoningDeltaReachesResponsesClient(t *testing.T) {
	fresh(t)
	openReasoningUpstream(t)
	body := `{"model":"vercel/deepseek-v4.1-flash-1214","stream":true,"input":[{"type":"message","role":"user","content":[{"type":"input_text","text":"2+2?"}]}]}`
	code, out := postTo(t, New(), "/v1/responses", body)
	if code != 200 {
		t.Fatalf("%d %s", code, out)
	}
	if strings.Contains(out, "response.reasoning.delta") || strings.Contains(out, "response.reasoning.done") {
		t.Errorf("OpenResponses reasoning event names reached the client:\n%s", out)
	}
	if !strings.Contains(out, "event: response.reasoning_summary_text.delta\n") {
		t.Errorf("no reasoning_summary_text delta event reached the client:\n%s", out)
	}
	var think, done strings.Builder
	for _, ln := range strings.Split(out, "\n") {
		data, ok := strings.CutPrefix(strings.TrimSpace(ln), "data: ")
		if !ok {
			continue
		}
		var ev struct {
			Type         string `json:"type"`
			Delta        string `json:"delta"`
			Text         string `json:"text"`
			SummaryIndex *int   `json:"summary_index"`
		}
		if json.Unmarshal([]byte(data), &ev) != nil {
			continue
		}
		switch ev.Type {
		case "response.reasoning_summary_text.delta":
			if ev.SummaryIndex == nil {
				t.Errorf("reasoning_summary_text.delta without summary_index: %s", data)
			}
			think.WriteString(ev.Delta)
		case "response.reasoning_summary_text.done":
			if ev.SummaryIndex == nil {
				t.Errorf("reasoning_summary_text.done without summary_index: %s", data)
			}
			done.WriteString(ev.Text)
		}
	}
	if think.String() != "Let me compute 2+2." || done.String() != "Let me compute 2+2." {
		t.Errorf("reasoning deltas %q, done %q, want %q\n%s", think.String(), done.String(), "Let me compute 2+2.", out)
	}
}

// The decoder on its own: OpenResponses' reasoning events say the same
// thinking as OpenAI's reasoning_text.delta, in the order they come.
func TestResponsesDecoderReadsOpenReasoningEvents(t *testing.T) {
	var got strings.Builder
	evs := decodeResponsesLines(t,
		openReasoningStream[2],
		openReasoningStream[3],
		openReasoningStream[4],
		openReasoningStream[5],
		openReasoningStream[6],
	)
	for _, ev := range evs {
		if ev.Kind == KThink {
			got.WriteString(ev.Text)
		}
	}
	if got.String() != "Let me compute 2+2." {
		t.Errorf("thinking %q, want %q", got.String(), "Let me compute 2+2.")
	}
}

// The summary alias OpenResponses also spells: response.reasoning_summary
// .delta/.done is read and relayed as the reasoning_summary_text events.
func TestOpenResponsesReasoningSummaryAlias(t *testing.T) {
	lines := []string{
		`{"type":"response.output_item.added","sequence_number":0,"output_index":0,"item":{"type":"reasoning","id":"rs_1","summary":[]}}`,
		`{"type":"response.reasoning_summary.delta","sequence_number":1,"item_id":"rs_1","output_index":0,"delta":"weighing it"}`,
		`{"type":"response.reasoning_summary.done","sequence_number":2,"item_id":"rs_1","output_index":0,"text":"weighing it"}`,
	}
	evs := translateStream(t, provider.Responses, provider.Responses, lines...)
	var think strings.Builder
	for _, ev := range evs {
		if ev["type"] == "response.reasoning_summary_text.delta" {
			think.WriteString(ev["delta"].(string))
		}
	}
	if think.String() != "weighing it" {
		t.Errorf("thinking %q, want %q", think.String(), "weighing it")
	}
}
