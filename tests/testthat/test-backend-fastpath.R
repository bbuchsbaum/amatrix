test_that("backend_for short-circuits live resident backends", {
  counter <- new.env(parent = emptyenv())

  with_registered_backend(
    "resident_choice_fastpath",
    make_recording_backend(
      counter,
      supported_ops = "ewise",
      cold_supported_ops = "ewise",
      resident_supported_ops = c("matmul", "ewise")
    ),
    {
      x <- adgeMatrix(matrix(1:4, nrow = 2), preferred_backend = "resident_choice_fastpath")
      backend <- get(
        "resident_choice_fastpath",
        envir = amatrix:::.amatrix_state$backends,
        inherits = FALSE
      )
      resident_key <- amatrix:::.amatrix_next_resident_key("resident_choice_fastpath")
      backend$resident_store(resident_key, as.matrix(x))
      resident_x <- amatrix:::.amatrix_bind_resident(x, "resident_choice_fastpath", resident_key)

      expect_identical(
        amatrix:::.amatrix_live_resident_backend(resident_x),
        "resident_choice_fastpath"
      )

      fast_backend <- backend
      fast_backend$capabilities <- function() {
        stop("planner fast path regressed: capabilities() should not be queried")
      }
      fast_backend$features <- function() {
        stop("planner fast path regressed: features() should not be queried")
      }
      assign(
        "resident_choice_fastpath",
        fast_backend,
        envir = amatrix:::.amatrix_state$backends
      )

      choice <- amatrix:::.amatrix_backend_for(resident_x, "matmul", y = diag(2))

      expect_identical(choice$name, "resident_choice_fastpath")
      expect_equal(as.matrix(resident_x %*% diag(2)), as.matrix(resident_x) %*% diag(2))
      expect_true(counter$matmul_resident >= 1L)
    }
  )
})

test_that("cold execution only probes drivers through the chosen candidate", {
  probes <- new.env(parent = emptyenv())
  first <- make_recording_backend(probes, supported_ops = "matmul")
  later <- make_recording_backend(new.env(), supported_ops = "matmul")
  first$available <- function() probes$ready
  later$available <- function() {
    probes$later <- probes$later + 1L
    TRUE
  }
  probes$ready <- TRUE
  probes$later <- 0L
  withr::local_options(list(amatrix.uncalibrated_min_elements = 0))
  with_registered_backend("cold_choice_first", first, {
    with_registered_backend("metal", later, {
      x <- adgeMatrix(matrix(1:4, 2), preferred_backend = "cold_choice_first", policy = "metal")
      y <- diag(2)
      probes$later <- 0L
      choose <- function() amatrix:::.amatrix_backend_for(x, "matmul", y)$name
      expect_identical(choose(), "cold_choice_first")
      expect_identical(probes$later, 0L)
      report <- amatrix_backend_plan(x, "matmul", y)
      expect_identical(report$chosen, "cold_choice_first")
      expect_identical(probes$later, 1L)
      probes$ready <- FALSE
      expect_identical(choose(), "metal")
      expect_identical(probes$later, 2L)
      expect_identical(amatrix_backend_plan(x, "matmul", y)$chosen, "metal")
    })
  })
})
