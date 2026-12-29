# Keep deliberately injected backend failures local to their test, including
# when an assertion aborts or the previous log had reached its size limit.
local_fallback_log <- function(env = parent.frame()) {
  state <- amatrix:::.amatrix_state
  previous <- state$fallback_log
  withr::defer(state$fallback_log <- previous, envir = env)
  amatrix_fallback_log_reset()
}
