# Write the arm-level continuous studies of four metadat sets to one CSV for the Rust planted-error
# example (crates/larch-agent/examples/meta_planted.rs). Usage: Rscript export_arms.R <out.csv>
# The data are GPL-2.0-or-later (metadat); keep the CSV local and never commit it.
suppressMessages(library(metafor))
out <- commandArgs(TRUE)[1]
rows <- function(set, paper, label, m1, sd1, n1, m2, sd2, n2)
  data.frame(set = set, paper = paper, label = gsub(",", ";", label),
             m1 = m1, sd1 = sd1, n1 = n1, m2 = m2, sd2 = sd2, n2 = n2)
d <- dat.curtis1998
all <- list(rows("curtis1998", d$paper,
                 paste(d$genus, d$species, d$xtrt, d$level, paste0(d$time, "d")),
                 d$m1i, d$sd1i, d$n1i, d$m2i, d$sd2i, d$n2i))
d <- dat.normand1999
all[[2]] <- rows("normand1999", d$study, d$source, d$m1i, d$sd1i, d$n1i, d$m2i, d$sd2i, d$n2i)
d <- dat.gibson2002
all[[3]] <- rows("gibson2002", paste(d$author, d$year), d$type,
                 d$m1i, d$sd1i, d$n1i, d$m2i, d$sd2i, d$n2i)
d <- dat.dagostino1998
d <- d[!is.na(d$mt) & !is.na(d$sdt) & !is.na(d$mc) & !is.na(d$sdc), ]
all[[4]] <- rows(paste0("dagostino1998-", d$outcome), d$study, d$drug,
                 d$mt, d$sdt, d$nt, d$mc, d$sdc, d$nc)
x <- do.call(rbind, all)
x <- x[complete.cases(x) & x$sd1 > 0 & x$sd2 > 0 & x$n1 >= 2 & x$n2 >= 2, ]
write.csv(x, out, row.names = FALSE)
cat(nrow(x), "rows\n"); print(table(x$set))
# References for the example's pooled check: lnRR (ROM) on curtis1998, REML, Wald test.
d <- dat.curtis1998
e <- escalc("ROM", m1i = m1i, sd1i = sd1i, n1i = n1i, m2i = m2i, sd2i = sd2i, n2i = n2i, data = d)
r <- rma(yi, vi, data = e, method = "REML")
cat(sprintf("curtis1998 ROM REML: estimate %.12f se %.12f tau2 %.12f I2 %.6f\n", r$b, r$se, r$tau2, r$I2))
