# Stands in for tests/testthat.R in the valgrind job of cran-extra-checks.yaml.
# Runs one part of the test files, named by AMATRIX_TEST_PART ("3/8" is the
# third of eight), and logs when each file starts, so that a run cut off by the
# time limit still shows where the time went.
library(testthat)
library(amatrix)

part <- as.integer(strsplit(Sys.getenv("AMATRIX_TEST_PART"), "/", fixed = TRUE)[[1L]])
stopifnot(length(part) == 2L, !anyNA(part), part[[1L]] >= 1L, part[[1L]] <= part[[2L]])

files <- sort(list.files("testthat", "^test-.*[.]R$"), method = "radix")
files <- files[(seq_along(files) - 1L) %% part[[2L]] == part[[1L]] - 1L]
names <- sub("^test-(.*)[.]R$", "\\1", files)

started <- proc.time()[["elapsed"]]
FileLog <- R6::R6Class("FileLog",
  inherit = Reporter,
  public = list(
    start_file = function(file) {
      message(sprintf("[%7.1f s] %s", proc.time()[["elapsed"]] - started, file))
    },
    end_reporter = function() {
      message(sprintf("[%7.1f s] finished %d files", proc.time()[["elapsed"]] - started, length(files)))
    }
  )
)

test_check(
  "amatrix",
  filter = paste0("^(", paste(gsub(".", "[.]", names, fixed = TRUE), collapse = "|"), ")$"),
  reporter = MultiReporter$new(reporters = list(CheckReporter$new(), FileLog$new()))
)
