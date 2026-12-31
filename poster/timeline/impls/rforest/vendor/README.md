Third-party code, not covered by the license of this repository.

`RFR.f` is an unmodified copy of Leo Breiman's random forest for regression, from
<https://www.stat.berkeley.edu/~breiman/RandomForests/reg_examples/RFR.f>
(sha256 `11171ffa987473b6f9435cd51b4298f9b361ed9564ee2d25218439db7e75d6da`),
kept here because that host has been unreachable before. `../setup-mac.sh` does
not use it: if its downloads fail, copy it by hand to
`../envs/breiman-fortran-RFR-2002/RFR.f`. The file states its license: "this is
free software and can be used for any purpose".
