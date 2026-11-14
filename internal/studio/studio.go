// Package studio is the training studio of phase 5b (tasks/05b-studio.md): a
// session that holds one model at a time, of internal/mlp or of internal/gpt
// (step 11 of tasks/07-gpt.md), built from a recipe, trains it while others
// read its status, its log and its charts, stops it, and samples from it and
// scores a text with it before, during and after its run. One goroutine, the
// owner, runs every use of the model (D7, design note 2); the others send it
// commands, and read what it publishes under a mutex. A run's losses reach the
// page in nats, with what turns them into bits per byte (tasks/06-bpe.md), the
// unit that cmd/mlp and cmd/train also report, and the only one in which runs on
// different tokenizers compare. The page that http.go embeds has two tabs, Train
// and Sample, and a dialog of help for each of its parts (tasks/07b-studio-ux.md).
// A session saves its model as a checkpoint, loads one, and resumes a run that
// was stopped (checkpoints.go, step 12 of tasks/08-tinystories.md). It samples
// at a temperature, with top-k and top-p, through a GPT's cache, and a sample
// on stories ends with its story (step 12 of tasks/09-inference.md).
package studio

import (
	"errors"
	"fmt"
	"io"
	"math"
	"slices"
	"strings"
	"sync"
	"time"
	"unicode/utf8"

	"llm/internal/dataset"
	"llm/internal/nn"
	"llm/internal/optim"
	"llm/internal/recipe"
	"llm/internal/tensor"
	"llm/internal/tokenizer"
	"llm/internal/trainer"
)

// State is where a session is in the life of its model (D3): Empty before
// the first Build, Ready with a model just built, Training and Stopping while
// it trains, and Done once its run has ended, finished, stopped or diverged,
// or with a model loaded from a checkpoint. Train starts a run from step 0
// once: Done goes on to Ready only through Build, and back to Training only
// through Resume, which continues the run from its last point.
type State string

const (
	Empty    State = "empty"
	Ready    State = "ready"
	Training State = "training"
	Stopping State = "stopping"
	Done     State = "done"
)

// action is what a caller asks of a session, and needs the states in which
// each is allowed (D3, D7). Stop is allowed in every state, and does nothing
// unless the session is training. A model that diverged cannot be sampled,
// saved or resumed, but it can score a text: its losses are NaN or +Inf. A run
// that has done all its steps cannot be resumed.
// The compare chart reads only the runs that have ended (D15), so it is
// allowed in every state; like every action, it is refused once the session
// is closed.
type action string

const (
	build   action = "build"
	train   action = "train"
	sample  action = "sample"
	score   action = "score"
	chart   action = "chart"
	csv     action = "csv"
	compare action = "compare"
	save    action = "save"
	load    action = "load"
	resume  action = "resume"
)

var needs = map[action][]State{
	build:   {Empty, Ready, Done},
	train:   {Ready},
	sample:  {Ready, Training, Stopping, Done},
	score:   {Ready, Training, Stopping, Done},
	chart:   {Ready, Training, Stopping, Done},
	csv:     {Ready, Training, Stopping, Done},
	compare: {Empty, Ready, Training, Stopping, Done},
	save:    {Done},
	load:    {Empty, Ready, Done},
	resume:  {Done},
}

var (
	// ErrState is wrapped by the error of an action that the session's state
	// does not allow (409 in D10).
	ErrState = errors.New("studio: not allowed in this state")
	// ErrNoChart is wrapped by the error of Chart for a name it does not draw
	// (404 in D10).
	ErrNoChart = errors.New("studio: no such chart")
)

// The bounds of a sample and of a text to score (D10, D18), so that one
// request cannot hold the owner for long: 10,000 characters take 0.06 s to
// sample with phase 4's model and 0.25 s with phase 5's recipe, a forward
// pass each, and 0.01 s and 0.04 s to score, in batches (BenchmarkScore, step
// 12 of tasks/09-inference.md). A GPT samples through its cache, one row for
// each id: 0.64 s with recipe.Phase7Sweep and 1.45 s at phase 7's d = 128,
// where reading its whole window for each id took 15 s and 18 s. To score, it
// still reads T ids for each, so it holds the owner, and its run, for longer:
// 3.3 s and 6.6 s, which is why the page's GPT is the first. A text to score
// is bounded as a prompt is.
const maxPrompt, maxSample = 10000, 10000

// Status is a copy of what the page shows of a session (D12), taken at one
// moment, so that its fields agree with each other. Its JSON (D10, json.go)
// has the keys of its tags, and those of statusJSON for the fields tagged
// "-": the last point and the numbers that may be NaN, which it writes as
// null.
type Status struct {
	State State `json:"state"`

	// Built is the number of the session's model: 1 for the first that Build
	// built, one more for each later one, and 0 while Empty. A sample, a score
	// and their errors are of one model, so the page forgets those it shows once
	// a status has another number (D12).
	Built int `json:"built"`

	Recipe  *recipe.Recipe `json:"recipe"`  // nil while Empty
	Command string         `json:"command"` // the command that runs Recipe (commandLine, done-when 2)
	Params  int            `json:"params"`  // the model's parameters
	Step    int            `json:"step"`    // the steps done
	Steps   int            `json:"steps"`   // the recipe's steps
	Last    *trainer.Point `json:"-"`       // the last point of the log; nil before the first

	// Resumable is whether Resume is allowed: the session is Done, with a model
	// that has not diverged and has steps left. The page enables Resume by it.
	Resumable bool `json:"resumable"`

	// The run's times (D17), in seconds, its evaluations and the samples drawn
	// in it included, since it started or was last resumed. Elapsed is the run's
	// so far, or the whole run's once it has ended, and 0 before it starts and
	// for a model loaded and not resumed; PerSec is the steps done in that time
	// over Elapsed, 0 before the first of them; Left is the time to the last
	// step at PerSec while training, NaN before the first of those steps, when
	// PerSec is 0, or when not training; Evaluating is the share of Elapsed spent
	// evaluating the points of the log.
	Elapsed, PerSec, Left, Evaluating float64 `json:"-"`

	Baseline float64 `json:"-"` // the counted bigram's val loss, the line to beat (recipe.Corpus.Baseline)

	// What 1 nat is in bits per byte (recipe.Corpus.BitsPerNat), at the
	// positions of Last.Train, and at those of Last.Val and Baseline. So the
	// page shows what cmd/mlp's report shows.
	TrainBits float64 `json:"trainBits"`
	ValBits   float64 `json:"valBits"`

	Note string `json:"note"` // why the run ended, once it has (note), after where it was resumed or loaded from
	Err  string `json:"err"`  // the message of the last action, if it failed: Build, Train, Sample or Score

	// The runs of the session that have ended, numbered from 1 in the order
	// they ended (D15), and the runs of the checkpoints it loaded. A run joins
	// them in the change that leaves it Done, so a Done status's model is the
	// last of them; a run resumed joins them again when it ends, with its whole
	// log. Status never leaves it nil, so that its JSON is a list.
	Runs []RunSummary `json:"runs"`
}

// RunSummary is what the page lists of a run that has ended (D15),
// finished, stopped or diverged, or of a checkpoint loaded. Its JSON (json.go)
// writes Val as null when it is not finite.
type RunSummary struct {
	N       int           `json:"n"` // numbered from 1
	Recipe  recipe.Recipe `json:"recipe"`
	Shape   string        `json:"shape"`   // Recipe.Shape
	Command string        `json:"command"` // as Status.Command
	Note    string        `json:"note"`    // why it ended, as Status.Note
	Steps   int           `json:"steps"`   // the steps done: the step of its last point
	Val     float64       `json:"-"`       // the val loss of its last point; NaN or ±Inf if it diverged there
	ValBits float64       `json:"valBits"` // what 1 nat of Val is in bits per byte, as Status.ValBits
}

// Score is what a model makes of a text (D18, step 11 of tasks/07-gpt.md): the
// loss of each of its pieces, the surprise of the model at it,
//
//	ℓ_t = −ln p(x_t | x_{t−n}, …, x_{t−1})   (nats, recipe.Model's Losses)
//
// at the steps done when it was scored. On characters a piece is one character
// and one id. On tokens it is as few tokens as make whole characters (cut), and
// its loss the sum over them, so a character whose token is half of it has two
// tokens over it. The context of the first ids reaches before the text, into the
// line breaks of recipe.Recipe.Pad, as those of a short prompt (recipe.Corpus.Prompt),
// so that every piece is scored and the first as the start of a line. Its JSON
// (json.go) writes Losses as "loss", and a loss or a Mean that is not finite as
// null.
type Score struct {
	Pieces  []string  `json:"pieces"`  // the text's pieces, in order, which join to the text
	Tokens  []int     `json:"tokens"`  // the ids of each piece, 1 each on characters
	Losses  []float64 `json:"-"`       // ℓ of each piece; NaN or +Inf where the logits are not finite
	Mean    float64   `json:"-"`       // the mean loss of an id: the text's loss, as the val loss is the val split's
	Uniform float64   `json:"uniform"` // ln V: the loss of every id under a uniform guess
	Unit    string    `json:"unit"`    // what an id is: "character" or "token" (recipe.Corpus.Unit)
	Step    int       `json:"step"`    // the steps done
}

// Session is the studio's one session (D3): at most one model, its recipe,
// its log and its ticks, and the runs that have ended (D15). Its methods may
// be called from any goroutine.
//
// The owner, a goroutine that NewSession starts, runs every use of the model:
// Build, Train, Sample and Score are commands that it takes from cmds. While
// it trains, it takes one in every tick, between two steps, where the model
// is consistent (design note 2): a sample and a score are served there, and
// Build and Train are refused. A command that the state does not allow is
// refused at once, without waiting for the owner, and the owner checks again
// when it takes it. Stop needs no owner: it closes the run's Done.
//
// What the others read is published under mu: the owner writes it there, and
// every reader copies it out, so that no lock is held over a step and no
// reader touches a tensor.
type Session struct {
	dataDir string
	ckptDir string        // the directory of checkpoints that Save writes and Load reads (checkpoints.go)
	cmds    chan command  // to the owner
	quit    chan struct{} // closed by Close: the owner returns
	ended   chan struct{} // closed once the owner has returned

	mu     sync.Mutex // guards the fields below, and those of m
	state  State
	m      *model // nil while Empty
	built  int    // Status.Built: the models built so far
	runs   []ended
	err    string
	closed bool
	subs   map[chan struct{}]struct{} // Subscribe's channels
}

// ended is a run that has ended (D15), or a checkpoint loaded: its summary,
// and its log of points for the compare chart, a few kB. Neither changes once
// the run has ended, and runs is only appended to, so that a reader that took
// runs under the mutex may go on reading them once it has released it. The
// model and its ticks are not kept.
type ended struct {
	summary RunSummary
	log     []trainer.Point
}

// model is a model built by Build or loaded by Load, and what its run has
// published. The owner writes its fields under the session's mutex, and only
// appends to ticks and log, so that a reader that took them under the mutex
// may go on reading them once it has released it: what it took is never
// written again (snapshot).
type model struct {
	recipe   recipe.Recipe
	command  string
	corpus   *recipe.Corpus
	run      *recipe.Run // its Model and Opt are the owner's alone
	params   int
	baseline float64

	trainBits, valBits float64 // Status.TrainBits and ValBits

	// base is the steps done before the first of ticks: 0 for a model built,
	// and the checkpoint's step for a model loaded, since a checkpoint keeps
	// the points of its log but not the ticks of its steps. Tick i is step
	// base + i + 1.
	base int

	// saved is the state of the run's loop at its last point (trainer.State),
	// which Save writes with the model and a run starts from: nil for a model
	// built, whose run starts at step 0; once Done, the last state that
	// trainer.Run gave Config.Save, or the checkpoint's for a model loaded.
	// Neither Save nor Resume takes a model that diverged (allows), so its
	// state is never read. It is the owner's alone.
	saved *trainer.State

	stop       chan struct{} // the run's Done, closed by Stop
	ticks      []trainer.Tick
	log        []trainer.Point
	first      int           // the steps done when the run started or was resumed, for its speed
	start, end time.Time     // of the run since then: zero before it starts, and end until it ends
	evaluating time.Duration // the time spent evaluating the points logged since then (D17)
	diverged   bool          // the run has ended on a point that Diverged, as cmd/mlp tests it
	note       string
}

// step returns the steps that m has done.
func (m *model) step() int { return m.base + len(m.ticks) }

// summary returns what the list of runs shows of m once its run has ended or
// it has been loaded, as the n-th run: its recipe, its note, and its last point.
func (m *model) summary(n int) RunSummary {
	last := m.log[len(m.log)-1]
	return RunSummary{N: n, Recipe: m.recipe, Shape: m.recipe.Shape(), Command: m.command, Note: m.note,
		Steps: last.Step, Val: last.Val, ValBits: m.valBits}
}

// command is an action that the owner runs. Its f gives the action's answer,
// which do waits for, and then, if not nil, what the owner runs after
// answering: a run, so that Train returns as soon as the run has started.
type command struct {
	f      func() (then func(), err error)
	answer chan error // capacity 1, so that the owner never waits on it
}

// NewSession returns an Empty session that loads its corpora from dataDir and
// keeps its checkpoints in ckptDir, which Save creates if it does not exist,
// and starts its owner. Close ends the owner.
func NewSession(dataDir, ckptDir string) *Session {
	s := &Session{dataDir: dataDir, ckptDir: ckptDir, cmds: make(chan command), quit: make(chan struct{}),
		ended: make(chan struct{}), state: Empty, subs: map[chan struct{}]struct{}{}}
	go s.own()
	return s
}

// own is the owner: it serves commands one at a time until Close.
func (s *Session) own() {
	defer close(s.ended)
	for {
		select {
		case c := <-s.cmds:
			s.serve(c)
		case <-s.quit:
			return
		}
	}
}

// serve runs c in the owner, answers it, and then runs what c leaves to run.
func (s *Session) serve(c command) {
	then, err := c.f()
	c.answer <- err
	if then != nil {
		then()
	}
}

// do has the owner run f for the action a, if the state allows a, and
// returns f's error: an error wrapping ErrState at once if the state does not
// allow a, and again if it no longer does when the owner takes the command or
// once the session is closed. It records the outcome in Err.
func (s *Session) do(a action, f func() (then func(), err error)) error {
	err := s.allowed(a)
	if err == nil {
		c := command{answer: make(chan error, 1), f: func() (func(), error) {
			if err := s.allowed(a); err != nil {
				return nil, err
			}
			return f()
		}}
		select {
		case s.cmds <- c:
			err = <-c.answer
		case <-s.quit:
			err = s.allowed(a) // closed: Close sets closed before it closes quit
		}
	}
	s.record(err)
	return err
}

// allowed returns nil if the session's state allows a, and otherwise an
// error wrapping ErrState that says why.
func (s *Session) allowed(a action) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.allows(a)
}

// allows is allowed, with s.mu held.
func (s *Session) allows(a action) error {
	switch {
	case s.closed:
		return fmt.Errorf("%w: %s: the session is closed", ErrState, a)
	case !slices.Contains(needs[a], s.state):
		names := make([]string, len(needs[a]))
		for i, st := range needs[a] {
			names[i] = string(st)
		}
		return fmt.Errorf("%w: %s while %s (%s needs %s)", ErrState, a, s.state, a, strings.Join(names, ", "))
	case a == sample && s.m.diverged:
		return fmt.Errorf("%w: sample from a model that diverged at step %d", ErrState, s.m.step())
	case (a == save || a == resume) && s.m.diverged:
		return fmt.Errorf("%w: %s a model that diverged at step %d", ErrState, a, s.m.step())
	case a == resume && s.m.step() == s.m.recipe.Steps:
		return fmt.Errorf("%w: resume while done: the run has done all its %d steps", ErrState, s.m.recipe.Steps)
	}
	return nil
}

// record sets Err to the message of err, or to "" if err is nil, and
// notifies the subscribers if that changes it.
func (s *Session) record(err error) {
	msg := ""
	if err != nil {
		msg = err.Error()
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.err != msg {
		s.err = msg
		s.notify()
	}
}

// update changes the session with f under the mutex, and notifies the
// subscribers.
func (s *Session) update(f func()) {
	s.mu.Lock()
	defer s.mu.Unlock()
	f()
	s.notify()
}

// notify tells every subscriber of a change, with s.mu held, without waiting
// for any (design note 4): a channel that already holds a notification keeps
// it, and the subscriber reads the status after this change too.
func (s *Session) notify() {
	for ch := range s.subs {
		select {
		case ch <- struct{}{}:
		default:
		}
	}
}

// Build builds a fresh model from r (D3), in place of the session's model if
// it has one: r passes Check, its corpus is loaded from the session's data
// directory, and recipe.New builds its model, optimizer and schedule. It is
// allowed while Empty, Ready or Done, and leaves the session Ready, with the
// next number in Built. It returns Check's error or Load's, and leaves the
// session as it was, or an error wrapping ErrState.
func (s *Session) Build(r recipe.Recipe) error {
	return s.do(build, func() (func(), error) {
		if err := r.Check(); err != nil {
			return nil, err
		}
		c, err := recipe.Load(s.dataDir, r)
		if err != nil {
			return nil, err
		}
		m := newModel(recipe.New(r, c), c)
		s.update(func() { s.state, s.m, s.built = Ready, m, s.built+1 })
		return nil, nil
	})
}

// newModel returns the model of the run x on the corpus c, as Build and Load
// make it, with what the status shows of it before it trains: its counted
// bigram, and what 1 nat is in bits per byte at its train and val columns.
func newModel(x *recipe.Run, c *recipe.Corpus) *model {
	baseline, _ := c.Baseline()
	return &model{recipe: x.Recipe, command: commandLine(x.Recipe), corpus: c, run: x, params: x.Model.NumParams(),
		baseline: baseline, trainBits: c.BitsPerNat(x.TC.Sample(x.Train, x.Val)), valBits: c.BitsPerNat(x.Val)}
}

// commandLine returns the command that runs r (done-when 2, done-when 6 of
// tasks/07-gpt.md): "go run" of the program of r's model, and r.Args.
func commandLine(r recipe.Recipe) string {
	program := "go run ./cmd/mlp"
	if r.Model == recipe.GPT {
		program = "go run ./cmd/train"
	}
	return strings.Join(append([]string{program}, r.Args()...), " ")
}

// Train starts training the model just built, for its recipe's steps, and
// returns once the run has started (D3, D7): the run goes on in the owner.
// It is allowed while Ready only, and leaves the session Training; the run
// leaves it Done. It returns an error wrapping ErrState otherwise.
func (s *Session) Train() error {
	return s.do(train, func() (func(), error) { return s.begin(), nil })
}

// Resume continues the run of the session's model from its last point, to its
// recipe's last step, as trainer.Run does from a State (D12 of
// tasks/08-tinystories.md): a run that Stop ended, in this session or in the
// one that saved its checkpoint, goes on as if it had never stopped. Its log
// goes on from the points it has, and its time and speed start again. It returns
// once the run has started, as Train does. It is allowed while Done, for a model
// that has not diverged and has steps left, and leaves the session Training; the
// run leaves it Done, and joins the session's runs again. It returns an error
// wrapping ErrState otherwise.
func (s *Session) Resume() error {
	return s.do(resume, func() (func(), error) { return s.begin(), nil })
}

// begin starts the run of the session's model, in the owner, for Train and
// Resume, which needs tells apart: it leaves the session Training, with the
// run's time and speed counted from now, and returns the run, for do to run
// once it has answered.
func (s *Session) begin() func() {
	var m *model
	s.update(func() {
		m = s.m
		m.stop, m.start, m.end, m.first, m.evaluating = make(chan struct{}), time.Now(), time.Time{}, m.step(), 0
		m.note = ""
		s.state = Training
	})
	return func() { s.run(m) }
}

// run trains m in the owner with trainer.Run and its recipe's settings, from
// the state of its last point (model.saved), or from step 0 for a model built,
// which has none, with the hooks of D6. Each tick is published, and then the
// owner serves at most one command, so that a client that keeps asking cannot
// hold the run; each point is published with the time of its evaluation, from
// the end of the last tick to the point (D17). Once trainer.Run returns, the
// run is Done, with its note, and its model has diverged if its last point
// has; in the same change, the run joins the session's runs (D15), and m keeps
// the state of its last point: the last that trainer.Run gave Config.Save, or
// the one it started from if it gave none.
func (s *Session) run(m *model) {
	x, c := m.run, m.corpus
	tc := x.TC
	from := m.saved
	saved := from
	tc.Done, tc.From = m.stop, from
	tc.Save = func(st trainer.State) error {
		saved = &st
		return nil
	}
	mark := m.start // the end of the last tick
	tc.Tick = func(k trainer.Tick) {
		s.update(func() { m.ticks = append(m.ticks, k) })
		select {
		case cmd := <-s.cmds:
			s.serve(cmd)
		default:
		}
		mark = time.Now()
	}
	tc.Report = func(p trainer.Point) {
		d := time.Since(mark)
		s.update(func() {
			m.log = append(m.log, p)
			m.evaluating += d
		})
	}
	log := trainer.Run(x.Model, c.IDs, x.Train, x.Val, x.Opt, tc)
	last := log[len(log)-1]
	why := note(last, m.recipe.Steps, tc.LR)
	if from != nil {
		why = fmt.Sprintf("resumed at step %d: %s", from.Step, why)
	}
	s.update(func() {
		m.end, m.note, m.diverged, m.saved = time.Now(), why, last.Diverged(), saved
		s.done(m)
	})
}

// done leaves the session Done with m, its model, which has just ended its run
// or been loaded, and adds m's run to the session's runs (D15), with s.mu held.
func (s *Session) done(m *model) {
	s.state = Done
	s.runs = append(s.runs, ended{m.summary(len(s.runs) + 1), m.log})
}

// note says why a run whose last point is last ended: it diverged (Point's
// Stopped and Diverged), it was stopped before its steps were done, with the
// rate it would have had next and the rate its schedule ends at (design note
// 3: stopping is not shortening), or it is done.
func note(last trainer.Point, steps int, lr optim.Schedule) string {
	switch {
	case last.Stopped():
		return fmt.Sprintf("diverged at step %d: the minibatch loss is not finite", last.Step)
	case last.Diverged():
		return fmt.Sprintf("diverged at step %d: the val loss is not finite", last.Step)
	case last.Step < steps:
		return fmt.Sprintf("stopped at step %d of %d; the rate is still %.3g, not the schedule's end, %.3g",
			last.Step, steps, lr(last.Step), lr(steps-1))
	}
	return fmt.Sprintf("done: %d steps", steps)
}

// Stop stops the run (D6, D7): it closes the run's Done, and leaves the
// session Stopping until the run has logged its last point. It does nothing
// unless the session is Training, and never waits.
func (s *Session) Stop() {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.stopRun()
}

// stopRun is Stop, with s.mu held.
func (s *Session) stopRun() {
	if s.state == Training {
		s.state = Stopping
		close(s.m.stop)
		s.notify()
	}
}

// Sample draws at most n ids after prompt from the session's model (D9 of
// tasks/04-mlp.md) by the sampler sp, nil for plain sampling, with the RNG of
// seed, and returns them as text, with the steps done when they were drawn. It
// draws through the model's Generate, which a GPT runs through its cache, and
// on a corpus of stories it stops at the first <|endoftext|>, which it drops
// (recipe.Corpus.Continue, D14 of tasks/09-inference.md). A token can be half a
// character, so what is not UTF-8 shows as U+FFFD (D14 of tasks/07-gpt.md). The
// prompt is padded to recipe.Recipe.Pad as recipe.Corpus.Prompt does. While
// Training it is served between two steps, and changes no number of the run
// (design note 2). It returns an error for n outside 0 … 10,000, a prompt of
// more than 10,000 characters or one that the vocabulary cannot encode, or a
// sampler that fails nn.Sampler.Check, and an error wrapping ErrState before
// the first Build or for a model that diverged.
func (s *Session) Sample(prompt string, n int, seed uint64, sp *nn.Sampler) (text string, step int, err error) {
	if n < 0 || n > maxSample || utf8.RuneCountInString(prompt) > maxPrompt {
		err = fmt.Errorf("studio: a sample of %d ids after a prompt of %d characters, want 0 to %d ids after at most %d characters",
			n, utf8.RuneCountInString(prompt), maxSample, maxPrompt)
	} else if bad := sp.Check(); bad != nil {
		err = fmt.Errorf("studio: sample: %w", bad)
	}
	if err != nil {
		s.record(err)
		return "", 0, err
	}
	err = s.do(sample, func() (func(), error) {
		m, at := s.current()
		ids, err := m.corpus.Prompt(prompt, m.recipe.Pad())
		if err != nil {
			return nil, err
		}
		out, err := drawSample(m.corpus, m.run.Model, tensor.NewRNG(seed), ids, n, sp)
		if err != nil {
			return nil, err
		}
		text, err = m.corpus.Tok.Decode(dataset.Ints(out)) // no error: Sample's ids are of the vocabulary
		text, step = strings.ToValidUTF8(text, "\uFFFD"), at
		return nil, err
	})
	return text, step, err
}

// current returns the session's model and the steps it has done, for a
// command of the owner that uses the model, Sample or Score. Both are
// published under the mutex; the tensors of the model are the owner's.
func (s *Session) current() (m *model, step int) {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.m, s.m.step()
}

// drawSample is c.Continue of m by s, with its one panic left as an error
// wrapping ErrState: once the prompt, n and s are checked, it panics only for
// logits that are not finite. A model may diverge before its run ends on a
// point that shows it, in an update or in the step whose loss is not finite,
// and a panic in the owner would end the program.
func drawSample(c *recipe.Corpus, m recipe.Model, rng *tensor.RNG, prompt []uint16, n int, s *nn.Sampler) (ids []uint16, err error) {
	defer func() {
		if p := recover(); p != nil {
			err = fmt.Errorf("%w: sample: %v", ErrState, p)
		}
	}()
	ids, _ = c.Continue(m, rng, prompt, n, s)
	return ids, nil
}

// Score scores text with the session's model (Score): the loss of each of
// its pieces. While Training it is served between two steps, as a sample is,
// and changes no number of the run (design note 2): the model evaluates, as
// Loss does. It returns an error for a text of no character or of more than
// 10,000, one that is not UTF-8 or one that the vocabulary cannot encode, and
// an error wrapping ErrState before the first Build. A model whose logits are
// not finite, as those of a model that diverged may be, scores NaN or +Inf.
func (s *Session) Score(text string) (Score, error) {
	var bad error
	switch n := utf8.RuneCountInString(text); {
	case n < 1 || n > maxPrompt:
		bad = fmt.Errorf("studio: score a text of %d characters, want 1 to %d", n, maxPrompt)
	case !utf8.ValidString(text):
		bad = errors.New("studio: score: a text that is not valid UTF-8")
	}
	if bad != nil {
		s.record(bad)
		return Score{}, bad
	}
	var sc Score
	err := s.do(score, func() (func(), error) {
		m, at := s.current()
		ids, err := m.corpus.Tok.Encode(text)
		if err != nil {
			return nil, fmt.Errorf("studio: score: %w", err)
		}
		pad, err := m.corpus.Prompt("", m.recipe.Pad()) // line breaks
		if err != nil {
			return nil, err
		}
		pos := make([]int, len(ids))
		for i := range pos {
			pos[i] = len(pad) + i
		}
		losses := m.run.Model.Losses(append(pad, dataset.Uint16s(ids)...), pos)
		var sum float64
		for _, l := range losses {
			sum += l
		}
		pieces, tokens, summed := cut(m.corpus.Tok, text, ids, losses)
		sc = Score{Pieces: pieces, Tokens: tokens, Losses: summed, Mean: sum / float64(len(losses)),
			Uniform: math.Log(float64(m.corpus.Tok.Size())), Unit: m.corpus.Unit, Step: at}
		return nil, nil
	})
	return sc, err
}

// cut cuts text, valid UTF-8 that encodes to ids, into the pieces of a Score, and
// sums the loss of each id into its piece. A piece ends after an id that ends a
// character of text: on tokens that is not every id, since a token can be half a
// character (D5 of tasks/06-bpe.md), and then the piece runs on to the first token
// that ends one. So the pieces join to text, and each is at most as long as it has
// to be. On characters every id is a piece.
//
// Panics for an id outside tok's vocabulary, which no id of Encode is.
func cut(tok tokenizer.Tokenizer, text string, ids []int, losses []float64) (pieces []string, tokens []int, summed []float64) {
	start, end, n, sum := 0, 0, 0, 0.0
	for i, id := range ids {
		part, err := tok.Decode([]int{id})
		if err != nil {
			panic("studio: cut: " + err.Error()) // it cannot be: Score's ids are Encode's
		}
		end, n, sum = end+len(part), n+1, sum+losses[i]
		if end == len(text) || utf8.RuneStart(text[end]) {
			pieces, tokens, summed = append(pieces, text[start:end]), append(tokens, n), append(summed, sum)
			start, n, sum = end, 0, 0
		}
	}
	return pieces, tokens, summed
}

// Status returns a copy of the session's status.
func (s *Session) Status() Status {
	s.mu.Lock()
	defer s.mu.Unlock()
	st := Status{State: s.state, Built: s.built, Left: math.NaN(), Err: s.err, Runs: make([]RunSummary, len(s.runs))}
	for i, r := range s.runs {
		st.Runs[i] = r.summary
	}
	m := s.m
	if m == nil {
		return st
	}
	r := m.recipe
	st.Recipe, st.Command, st.Params, st.Baseline, st.Note = &r, m.command, m.params, m.baseline, m.note
	st.TrainBits, st.ValBits = m.trainBits, m.valBits
	st.Step, st.Steps, st.Resumable = m.step(), r.Steps, s.allows(resume) == nil
	if n := len(m.log); n > 0 {
		last := m.log[n-1]
		st.Last = &last
	}
	var elapsed time.Duration
	switch {
	case !m.end.IsZero():
		elapsed = m.end.Sub(m.start)
	case !m.start.IsZero():
		elapsed = time.Since(m.start)
	}
	if elapsed > 0 {
		st.Elapsed = elapsed.Seconds()
		st.PerSec = float64(st.Step-m.first) / st.Elapsed
		st.Evaluating = m.evaluating.Seconds() / st.Elapsed
	}
	if s.state == Training && st.Step > m.first {
		st.Left = float64(st.Steps-st.Step) / st.PerSec
	}
	return st
}

// Subscribe returns a channel of capacity 1 that receives a notification
// after every change of the status, and only then, and the function that ends
// the subscription. The session never waits for a subscriber (design note 4):
// changes made before a notification is read merge into it, so a subscriber
// that reads the status after each notification has seen the last change.
func (s *Session) Subscribe() (changed <-chan struct{}, cancel func()) {
	ch := make(chan struct{}, 1)
	s.mu.Lock()
	s.subs[ch] = struct{}{}
	s.mu.Unlock()
	return ch, func() {
		s.mu.Lock()
		delete(s.subs, ch)
		s.mu.Unlock()
	}
}

// snapshot returns a copy of the session's model as it is, for a reader that
// does not use the model itself, if the state allows a: a chart or the log.
func (s *Session) snapshot(a action) (model, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if err := s.allows(a); err != nil {
		return model{}, err
	}
	return *s.m, nil
}

// WriteCSV writes the log of the session's model as trainer.WriteCSV does, which
// is cmd/mlp's -csv (done-when 2): the points logged so far, only the header
// before training. It returns an error wrapping ErrState before the first
// Build, or the first error of w.
func (s *Session) WriteCSV(w io.Writer) error {
	m, err := s.snapshot(csv)
	if err != nil {
		return err
	}
	return trainer.WriteCSV(w, m.log)
}

// Close stops a run, refuses every later action, the reads of Chart and
// WriteCSV too, and returns once the owner has ended. Status and Subscribe
// still work.
func (s *Session) Close() {
	s.mu.Lock()
	s.stopRun()
	if !s.closed {
		s.closed = true
		close(s.quit)
	}
	s.mu.Unlock()
	<-s.ended
}
