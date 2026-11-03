package studio

import (
	"encoding/json"
	"io/fs"
	"maps"
	"math"
	"os"
	"os/exec"
	"reflect"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"testing"

	"llm/internal/recipe"
	"llm/internal/testutil"
	"llm/internal/trainer"
)

// pageTypes are the files of the page (D12) and the media types they are
// served with: a module script needs a JavaScript type, or the browser
// refuses to run it.
var pageTypes = map[string]string{
	"index.html": "text/html",
	"style.css":  "text/css",
	"app.js":     "text/javascript",
	"logic.mjs":  "text/javascript",
}

// TestPageFiles is D12 and done-when 5: the program embeds the page's four
// files and no other (not logic.test.mjs), serves each with its type, and
// everything they load is one of them: the /static/ paths that index.html
// names and the modules that a script imports. Every file but index.html is
// loaded. None names a URL with a scheme or one that starts with //, so the
// page loads nothing from outside the program; none parses text as HTML; and
// the page shows the charts that Chart draws.
func TestPageFiles(t *testing.T) {
	srv := serve(t, newSession(t, testutil.CorpusDir(t, abText)))
	entries, err := fs.ReadDir(static, ".")
	if err != nil {
		t.Fatal(err)
	}
	var names []string
	for _, e := range entries {
		names = append(names, e.Name())
	}
	if want := slices.Sorted(maps.Keys(pageTypes)); !slices.Equal(names, want) {
		t.Errorf("embedded %q, want %q", names, want)
	}
	ref := regexp.MustCompile(`(?:src|href)="/static/([^"]+)"|from "\./([^"]+)"`)
	// A URL with a scheme, or one that starts with // and takes the page's.
	outside := regexp.MustCompile(`://|["'(=]//`)
	// What would parse text as HTML (D12).
	html := regexp.MustCompile(`innerHTML|outerHTML|insertAdjacentHTML|document\.write`)
	chart := regexp.MustCompile(`data-chart="([^"]+)"`)
	loaded, drawn := map[string]bool{}, map[string]bool{}
	for name, typ := range pageTypes {
		b, err := fs.ReadFile(static, name)
		if err != nil {
			t.Fatal(err)
		}
		for _, re := range []*regexp.Regexp{outside, html} {
			if i := re.FindIndex(b); i != nil {
				t.Errorf("%s has %q", name, b[max(0, i[0]-20):min(len(b), i[1]+20)])
			}
		}
		for _, m := range ref.FindAllStringSubmatch(string(b), -1) {
			loaded[m[1]+m[2]] = true
		}
		for _, m := range chart.FindAllStringSubmatch(string(b), -1) {
			drawn[m[1]] = true
		}
		path := "/static/" + name
		if name == "index.html" {
			path = "/"
		}
		code, got, body, err := request(srv.Client(), "GET", srv.URL+path, "")
		if err != nil || code != 200 || got != typ || body != string(b) {
			t.Errorf("GET %s: %d %s (%v), want 200 %s and the file", path, code, got, err, typ)
		}
	}
	for name := range loaded {
		if pageTypes[name] == "" {
			t.Errorf("the page loads %s, which is not one of its files", name)
		}
	}
	for name := range pageTypes {
		if name != "index.html" && !loaded[name] {
			t.Errorf("no file of the page loads %s", name)
		}
	}
	if got, want := slices.Sorted(maps.Keys(drawn)), slices.Sorted(maps.Keys(charts)); !slices.Equal(got, want) {
		t.Errorf("the page shows the charts %q, want those that Chart draws, %q", got, want)
	}
}

// kinds returns the fields of recipe.Recipe as logic.mjs's fields has them:
// for each, in order, its JSON key and the kind of its value, "int" for a
// whole number, "float", "bool", or "choice" for a string.
func kinds() [][2]string {
	kind := map[reflect.Kind]string{reflect.Int: "int", reflect.Uint64: "int", reflect.Float64: "float",
		reflect.Bool: "bool", reflect.String: "choice"}
	var fields [][2]string
	for f := range reflect.TypeFor[recipe.Recipe]().Fields() {
		fields = append(fields, [2]string{f.Tag.Get("json"), kind[f.Type.Kind()]})
	}
	return fields
}

// TestPageData: testdata/page.json, which logic.test.mjs reads, holds what
// the server sends and decides: the fields of a recipe with their kinds
// (kinds), the body of /api/presets, statuses in each state as JSON (D10)
// with their runs (D15), the states that each action needs (needs), the
// most runs that the compare chart draws (maxCompare), and the scores of a
// text by a model that has trained, by one that diverged (D18) and by a GPT on
// tokens. So the page's tests run on the server's keys, kinds and nulls, its
// buttons follow the server's states, and it lets no more runs be ticked than
// Compare draws. The statuses' numbers are made up, but each is a status that a
// session can show (consistent); so are the scores' losses, of which one is
// past ln V.
func TestPageData(t *testing.T) {
	srv := serve(t, newSession(t, testutil.CorpusDir(t, abText)))
	_, _, presets, err := request(srv.Client(), "GET", srv.URL+"/api/presets", "")
	if err != nil {
		t.Fatal(err)
	}
	nan, inf := math.NaN(), math.Inf(1)
	p4, p5, p7, fast := recipe.Phase4(), recipe.Phase5(), recipe.Phase7Sweep(), recipe.Phase4()
	fast.LR = 30
	run := func(n int, r recipe.Recipe, note string, steps int, val float64) RunSummary {
		return RunSummary{N: n, Recipe: r, Shape: r.Shape(), Command: commandLine(r), Note: note, Steps: steps, Val: val, ValBits: 1.5}
	}
	done := run(1, p4, "done: 50000 steps", 50000, 1.7689)
	stopped := "stopped at step 1234 of 50000; the rate is still 0.00299, not the schedule's end, 0.0003"
	diverged := "diverged at step 7: the minibatch loss is not finite"
	statuses := map[string]Status{
		"empty": {State: Empty, Left: nan, Runs: []RunSummary{}},
		"ready": {State: Ready, Built: 1, Recipe: &p4, Command: commandLine(p4), Params: 50769, Steps: 50000, Left: nan,
			Baseline: 2.4547, Runs: []RunSummary{}},
		"training": {State: Training, Built: 2, Recipe: &p5, Command: commandLine(p5), Params: 150913, Step: 1234, Steps: 50000,
			Last:    &trainer.Point{Step: 1000, Batch: 1.75, Train: 1.6, Val: 1.65, Norm: 0.5, MaxNorm: 1.25},
			Elapsed: 10.5, PerSec: 1234 / 10.5, Left: 414.95, Evaluating: 0.089, Baseline: 2.4547, Runs: []RunSummary{done}},
		"stopped": {State: Done, Built: 2, Recipe: &p5, Command: commandLine(p5), Params: 150913, Step: 1234, Steps: 50000,
			Last:    &trainer.Point{Step: 1234, Batch: 1.7, Train: 1.55, Val: 1.6125, Norm: 0.5, MaxNorm: 1, Clipped: 3},
			Elapsed: 14.6, PerSec: 1234 / 14.6, Left: nan, Evaluating: 0.2534, Baseline: 2.4547, Note: stopped,
			Runs: []RunSummary{done, run(2, p5, stopped, 1234, 1.6125)}},
		"gpt": {State: Training, Built: 1, Recipe: &p7, Command: commandLine(p7), Params: 208320, Step: 1234, Steps: 3000,
			Last:    &trainer.Point{Step: 1000, Batch: 1.75, Train: 1.6, Val: 1.65, Norm: 0.5, MaxNorm: 1.25},
			Elapsed: 150, PerSec: 1234.0 / 150, Left: 214.68, Evaluating: 0.2, Baseline: 2.4547, Runs: []RunSummary{}},
		"diverged": {State: Done, Built: 1, Recipe: &fast, Command: commandLine(fast), Params: 50769, Step: 7, Steps: 50000,
			Last:    &trainer.Point{Step: 7, Batch: inf, Train: nan, Val: nan, Norm: nan, MaxNorm: inf},
			Elapsed: 0.05, PerSec: 7 / 0.05, Left: nan, Baseline: 2.4547, Note: diverged,
			Runs: []RunSummary{run(1, fast, diverged, 7, nan)}},
	}
	for name, st := range statuses {
		if st.Recipe != nil {
			st.TrainBits, st.ValBits = 1.25, 1.5
			statuses[name] = st
		}
		if err := consistent(st); err != nil {
			t.Errorf("the status %s: %v", name, err)
		}
	}
	uniform := math.Log(65)
	scores := map[string]Score{
		"trained": {Pieces: strings.Split("To be\n", ""), Tokens: []int{1, 1, 1, 1, 1, 1}, Losses: []float64{2.5, 0.75, 0.125, 3, 0.5, 6},
			Mean: 12.875 / 6, Uniform: uniform, Unit: "character", Step: 1234},
		"diverged": {Pieces: []string{"T", "o"}, Tokens: []int{1, 1}, Losses: []float64{nan, nan}, Mean: nan, Uniform: uniform,
			Unit: "character", Step: 7},
		"tokens": {Pieces: []string{"the", "ł", "\n", "\n\n", "🙂"}, Tokens: []int{1, 2, 1, 1, 4}, Losses: []float64{0.5, 5, 1, 0.5, 40},
			Mean: 47 / 9.0, Uniform: math.Log(1024), Unit: "token", Step: 1234},
	}
	b, err := json.MarshalIndent(struct {
		Fields     [][2]string        `json:"fields"`
		Presets    json.RawMessage    `json:"presets"`
		Needs      map[action][]State `json:"needs"`
		MaxCompare int                `json:"maxCompare"`
		Statuses   map[string]Status  `json:"statuses"`
		Scores     map[string]Score   `json:"scores"`
	}{kinds(), json.RawMessage(presets), needs, maxCompare, statuses, scores}, "", "  ")
	if err != nil {
		t.Fatal(err)
	}
	file, err := os.ReadFile("testdata/page.json")
	if err != nil {
		t.Fatal(err)
	}
	var got, want any
	if err := json.Unmarshal(file, &got); err != nil {
		t.Fatalf("testdata/page.json: %v", err)
	}
	if err := json.Unmarshal(b, &want); err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("testdata/page.json is not what the server sends; it should read\n%s", b)
	}
}

// TestLogic runs the tests of the page's logic, logic.test.mjs, under
// node --test (D2), if Node 20 or later is installed, and skips otherwise.
func TestLogic(t *testing.T) {
	node, err := exec.LookPath("node")
	if err != nil {
		t.Skip("no node: the page's logic is tested with Node 20 or later")
	}
	out, err := exec.Command(node, "--version").Output()
	version := strings.TrimSpace(string(out))
	major, _, _ := strings.Cut(strings.TrimPrefix(version, "v"), ".")
	if n, e := strconv.Atoi(major); err != nil || e != nil || n < 20 {
		t.Skipf("node %q (%v): the page's logic is tested with Node 20 or later", version, err)
	}
	if out, err := exec.Command(node, "--test", "static/logic.test.mjs").CombinedOutput(); err != nil {
		t.Fatalf("node --test static/logic.test.mjs: %v\n%s", err, out)
	}
	t.Logf("node %s: the tests of logic.mjs pass", version)
}
