package dataset

// MappedFiles returns the number of files mapped and not yet unmapped, for the
// tests of MapTokens and Close.
func MappedFiles() int64 { return mappedFiles.Load() }

// IDsOf is idsOf, for a test of the copy that an odd address gets.
var IDsOf = idsOf
