package studio

import (
	"bytes"
	"embed"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"mime"
	"net/http"
	"net/netip"
	"net/url"
	"slices"
	"strconv"
	"strings"
	"time"

	"tolk/internal/dataset"
	"tolk/internal/nn"
	"tolk/internal/recipe"
)

//go:embed static/index.html static/style.css static/app.js static/logic.mjs static/logo.png static/icon.png
var embedded embed.FS

// static holds the page (D12): index.html, which / serves, and the files of
// /static/, the logo and the icon among them (D5 of tasks/07b-studio-ux.md).
// Its tests, logic.test.mjs, stay out of the program.
var static, _ = fs.Sub(embedded, "static") // no error: "static" is a valid path

// maxBody is the most bytes of a request's body that a handler reads (D10).
const maxBody = 1 << 20

// eventGap is the least time between two events of a stream (D8): at most 4
// a second.
const eventGap = 250 * time.Millisecond

// Handler returns the studio's HTTP handler for s: the routes of the API
// sketch, inside D11's checks (guard and http.CrossOriginProtection).
//
//   - GET / is the page, and GET /static/{file} its other files.
//   - GET /api/status is s.Status() as JSON, and GET /api/events the same
//     after every change, as server-sent events (events).
//   - GET /api/presets is {"corpora", "phase4", "phase5", "phase7"}: the corpora
//     that dataset.Load and dataset.Stories know, and the recipes the form
//     starts from.
//   - POST /api/build takes a recipe, POST /api/train and /api/resume take
//     {"device"}, a Device: "gpu" for the GPU, and the CPU if left out,
//     POST /api/stop no body, and POST /api/save and /api/load take {"name"}, a
//     checkpoint's; they answer with the status after the action.
//   - GET /api/checkpoints is {"checkpoints"}: s.Checkpoints(), the names that
//     /api/load takes.
//   - POST /api/sample takes {"model", "prompt", "n", "seed", "temp", "topk",
//     "topp"}, the last three a sampler's settings, 1, 0 and 1 if left out, and
//     answers s.Sample's Drawn, {"prompt", "text", "step"}, the prompt and the
//     text each a list of pieces {"text"}, or {"text", "special": true} for a
//     special token by its name (step 11 of tasks/12-finetune.md); POST
//     /api/score takes {"model", "text"} and
//     answers s.Score of it. The model is a Source: "gpt2" for GPT-2, and the
//     session's model if left out (step 10 of tasks/10-gpt2.md).
//   - GET /chart/{name}.svg is s.Chart(name), and GET
//     /chart/compare.svg?runs=1,3 s.Compare of the runs 1 and 3 (D15).
//   - GET /log.csv is s.WriteCSV.
//
// A body is one JSON value of at most 1 MB with no unknown key (decode). An
// action that fails answers {"error": message}, with the code of D10 (fail):
// 409 for an action that the state does not allow, 404 for a chart that does
// not exist, and 400 for any other error, among them a recipe that fails
// Check and a compare chart of runs that it cannot draw.
func Handler(s *Session) http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("GET /{$}", func(w http.ResponseWriter, r *http.Request) {
		http.ServeFileFS(w, r, static, "index.html")
	})
	mux.HandleFunc("GET /static/{file}", func(w http.ResponseWriter, r *http.Request) {
		http.ServeFileFS(w, r, static, r.PathValue("file"))
	})
	mux.HandleFunc("GET /api/status", func(w http.ResponseWriter, r *http.Request) {
		reply(w, http.StatusOK, s.Status())
	})
	mux.HandleFunc("GET /api/events", func(w http.ResponseWriter, r *http.Request) {
		events(w, r, s)
	})
	mux.HandleFunc("GET /api/presets", func(w http.ResponseWriter, r *http.Request) {
		reply(w, http.StatusOK, struct {
			Corpora []string      `json:"corpora"`
			Phase4  recipe.Recipe `json:"phase4"`
			Phase5  recipe.Recipe `json:"phase5"`
			Phase7  recipe.Recipe `json:"phase7"`
		}{corpora(), recipe.Phase4(), recipe.Phase5(), recipe.Phase7Sweep()})
	})
	mux.HandleFunc("GET /api/checkpoints", func(w http.ResponseWriter, r *http.Request) {
		names, err := s.Checkpoints()
		if err != nil {
			fail(w, err)
			return
		}
		reply(w, http.StatusOK, struct {
			Checkpoints []string `json:"checkpoints"`
		}{names})
	})
	mux.HandleFunc("POST /api/build", func(w http.ResponseWriter, r *http.Request) {
		var rc recipe.Recipe
		err := decode(w, r, &rc)
		if err == nil {
			err = s.Build(rc)
		}
		status(w, s, err)
	})
	mux.HandleFunc("POST /api/train", running(s, s.Train))
	mux.HandleFunc("POST /api/resume", running(s, s.Resume))
	mux.HandleFunc("POST /api/save", named(s, s.Save))
	mux.HandleFunc("POST /api/load", named(s, s.Load))
	mux.HandleFunc("POST /api/stop", func(w http.ResponseWriter, r *http.Request) {
		s.Stop()
		status(w, s, nil)
	})
	mux.HandleFunc("POST /api/sample", func(w http.ResponseWriter, r *http.Request) {
		plain := nn.Plain() // a setting left out is plain sampling's
		q := struct {
			Model  Source  `json:"model"`
			Prompt string  `json:"prompt"`
			N      int     `json:"n"`
			Seed   uint64  `json:"seed"`
			Temp   float64 `json:"temp"`
			TopK   int     `json:"topk"`
			TopP   float64 `json:"topp"`
		}{Temp: plain.Temp, TopK: plain.TopK, TopP: plain.TopP}
		if err := decode(w, r, &q); err != nil {
			fail(w, err)
			return
		}
		d, err := s.Sample(q.Model, q.Prompt, q.N, q.Seed, &nn.Sampler{Temp: q.Temp, TopK: q.TopK, TopP: q.TopP})
		if err != nil {
			fail(w, err)
			return
		}
		reply(w, http.StatusOK, d)
	})
	mux.HandleFunc("POST /api/score", func(w http.ResponseWriter, r *http.Request) {
		var q struct {
			Model Source `json:"model"`
			Text  string `json:"text"`
		}
		if err := decode(w, r, &q); err != nil {
			fail(w, err)
			return
		}
		sc, err := s.Score(q.Model, q.Text)
		if err != nil {
			fail(w, err)
			return
		}
		reply(w, http.StatusOK, sc)
	})
	mux.HandleFunc("GET /chart/{file}", func(w http.ResponseWriter, r *http.Request) {
		file := r.PathValue("file")
		name, svg := strings.CutSuffix(file, ".svg")
		render(w, "image/svg+xml", func(w io.Writer) error {
			switch {
			case !svg:
				return fmt.Errorf("%w: %q, want a name.svg", ErrNoChart, file)
			case name == "compare":
				runs, err := runNumbers(r.URL.Query().Get("runs"))
				if err != nil {
					return err
				}
				return s.Compare(w, runs)
			}
			return s.Chart(w, name)
		})
	})
	mux.HandleFunc("GET /log.csv", func(w http.ResponseWriter, r *http.Request) {
		render(w, "text/csv; charset=utf-8", s.WriteCSV)
	})
	return guard(http.NewCrossOriginProtection().Handler(mux))
}

// named answers an action of s that takes a checkpoint's name, Save or Load,
// whose body is {"name"}, with the status after it.
func named(s *Session, action func(name string) error) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		var q struct {
			Name string `json:"name"`
		}
		err := decode(w, r, &q)
		if err == nil {
			err = action(q.Name)
		}
		status(w, s, err)
	}
}

// running answers an action of s that starts a run on a device, Train or
// Resume, whose body is {"device"}, with the status after it.
func running(s *Session, action func(on Device) error) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		var q struct {
			Device Device `json:"device"`
		}
		err := decode(w, r, &q)
		if err == nil {
			err = action(q.Device)
		}
		status(w, s, err)
	}
}

// corpora returns the names of the corpora that the form offers, sorted: the
// texts that dataset.Load knows and the stories that dataset.Stories knows. A
// model of stories reads tokens (D4 of tasks/08-tinystories.md), and the
// form shows the recipe of a checkpoint loaded, which may well be of stories.
func corpora() []string {
	names := slices.Concat(dataset.Corpora(), dataset.StoryCorpora())
	slices.Sort(names)
	return names
}

// guard refuses, before h sees them, the requests that D11 refuses and
// http.CrossOriginProtection does not (design note 6): a Host that is not a
// loopback name with 403, so that a page whose name is rebound to the
// loopback address cannot read the answers (DNS rebinding), and a POST whose
// body is not JSON with 415, since a cross-origin fetch can send JSON only
// after a preflight, which the studio never grants.
func guard(h http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if host := (&url.URL{Host: r.Host}).Hostname(); !LoopbackHost(host) {
			http.Error(w, fmt.Sprintf("studio: Host %q is not a loopback name", r.Host), http.StatusForbidden)
			return
		}
		if r.Method == http.MethodPost {
			if t, _, err := mime.ParseMediaType(r.Header.Get("Content-Type")); err != nil || t != "application/json" {
				http.Error(w, "studio: a POST carries application/json", http.StatusUnsupportedMediaType)
				return
			}
		}
		h.ServeHTTP(w, r)
	})
}

// LoopbackHost reports whether host, a name or an IP address without a port,
// is localhost or a loopback address, of 127.0.0.0/8 or ::1 (D11): the only
// addresses that cmd/studio listens on, and the only Host that Handler
// answers.
func LoopbackHost(host string) bool {
	ip, err := netip.ParseAddr(host)
	return strings.EqualFold(host, "localhost") || err == nil && ip.IsLoopback()
}

// runNumbers returns the run numbers of the query's runs, "1,3", for
// Compare, and none for "". It returns an error for a part that is not a
// whole number.
func runNumbers(text string) ([]int, error) {
	if text == "" {
		return nil, nil
	}
	var runs []int
	for part := range strings.SplitSeq(text, ",") {
		n, err := strconv.Atoi(part)
		if err != nil {
			return nil, fmt.Errorf("studio: runs %q, want run numbers separated by commas", text)
		}
		runs = append(runs, n)
	}
	return runs, nil
}

// decode reads r's body, at most maxBody bytes, as one JSON value into v. A
// key that v has no field for is an error (D10), and so is anything after the
// value.
func decode(w http.ResponseWriter, r *http.Request, v any) error {
	d := json.NewDecoder(http.MaxBytesReader(w, r.Body, maxBody))
	d.DisallowUnknownFields()
	if err := d.Decode(v); err != nil {
		return fmt.Errorf("studio: the request's body: %w", err)
	}
	if _, err := d.Token(); err != io.EOF {
		return errors.New("studio: the request's body has more than one JSON value")
	}
	return nil
}

// reply writes v as a line of JSON with the status code, or answers 500 if v
// has no JSON.
func reply(w http.ResponseWriter, code int, v any) {
	b, err := json.Marshal(v)
	if err != nil {
		http.Error(w, err.Error(), http.StatusInternalServerError)
		return
	}
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(code)
	w.Write(append(b, '\n'))
}

// fail writes err as {"error": message}, with the status code of D10: 409 if
// err wraps ErrState, 404 if it wraps ErrNoChart, and 400 otherwise.
func fail(w http.ResponseWriter, err error) {
	code := http.StatusBadRequest
	switch {
	case errors.Is(err, ErrState):
		code = http.StatusConflict
	case errors.Is(err, ErrNoChart):
		code = http.StatusNotFound
	}
	reply(w, code, struct {
		Error string `json:"error"`
	}{err.Error()})
}

// status answers an action of s that returned err: with err if it is not
// nil, and otherwise with the status after it.
func status(w http.ResponseWriter, s *Session, err error) {
	if err != nil {
		fail(w, err)
		return
	}
	reply(w, http.StatusOK, s.Status())
}

// render writes to w what f writes, with the content type, once f has
// returned nil, or else f's error: so that an error never follows half a
// chart.
func render(w http.ResponseWriter, contentType string, f func(io.Writer) error) {
	var b bytes.Buffer
	if err := f(&b); err != nil {
		fail(w, err)
		return
	}
	w.Header().Set("Content-Type", contentType)
	w.Write(b.Bytes())
}

// events streams the status of s as server-sent events (D8): an event
// "status" whose data is s.Status() in JSON, at once, and again after every
// change, at least eventGap after the one before. A change that comes sooner
// waits, and those that come while it waits merge into the next event, which
// is the whole status. It returns when the request's context ends: the
// browser has closed the page, or the server is shutting down.
func events(w http.ResponseWriter, r *http.Request, s *Session) {
	changed, cancel := s.Subscribe() // before the first status, so that no change is missed
	defer cancel()
	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	rc, enc, done := http.NewResponseController(w), json.NewEncoder(w), r.Context().Done()
	for {
		io.WriteString(w, "event: status\ndata: ")
		if enc.Encode(s.Status()) != nil { // a line of JSON, then the blank line that ends the event
			return
		}
		io.WriteString(w, "\n")
		if rc.Flush() != nil {
			return
		}
		next := time.After(eventGap)
		select {
		case <-changed:
		case <-done:
			return
		}
		select {
		case <-next:
		case <-done:
			return
		}
	}
}
