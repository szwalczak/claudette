package gpt

// ByHand and DrawsAsByHand are byHand and drawsAsByHand, for the test of the
// cache on GPT-2's weights (gpt2_test.go). That test loads the weights through
// package gpt2, which imports gpt, so it is in package gpt_test.
var (
	ByHand        = byHand
	DrawsAsByHand = drawsAsByHand
)
