#!/bin/bash
set -e

PARM=NON_HEME_TNC_solv.prmtop
INIT=NON_HEME_TNC_solv.inpcrd

echo "===== MD PIPELINE START ====="

################################
echo "Stage 1 — Minimize solvent"
################################
pmemd.cuda -O \
-i min1.in \
-o min1.out \
-p $PARM \
-c $INIT \
-r min1.rst \
-ref $INIT \
-inf min1.info

################################
echo "Stage 2 — Minimize sidechains"
################################
pmemd.cuda -O \
-i min2.in \
-o min2.out \
-p $PARM \
-c min1.rst \
-r min2.rst \
-ref min1.rst \
-inf min2.info

################################
echo "Stage 3 — Full minimize"
################################
pmemd.cuda -O \
-i min3.in \
-o min3.out \
-p $PARM \
-c min2.rst \
-r min3.rst \
-inf min3.info

################################
echo "Stage 4 — Heating (NVT)"
################################
pmemd.cuda -O \
-i heat.in \
-o heat.out \
-p $PARM \
-c min3.rst \
-r heat.rst \
-x heat.nc \
-ref min3.rst \
-inf heat.info


################################
echo "Stage 5 — NPT density (strong restraint)"
################################
pmemd.cuda -O \
-i npt.in \
-o npt.out \
-p $PARM \
-c heat.rst \
-r npt.rst \
-x npt.nc \
-ref heat.rst \
-inf npt.info

################################
echo "Stage 6 — NPT density (weak restraint)"
################################
pmemd.cuda -O \
-i npt_eq.in \
-o npt_eq.out \
-p $PARM \
-c npt.rst \
-r npt_eq.rst \
-x npt_eq.nc \
-ref npt.rst \
-inf npt_eq.info

################################
echo "Stage 7 — NPT density (free)"
################################
pmemd.cuda -O \
-i npt_free.in \
-o npt_free.out \
-p $PARM \
-c npt_eq.rst \
-r npt_free.rst \
-x npt_free.nc \
-inf npt_free.info

################################
echo "Stage 8 — Production MD"
################################
pmemd.cuda -O \
-i prod.in \
-o prod.out \
-p $PARM \
-c npt_free.rst \
-r prod.rst \
-x prod.nc \
-inf prod.info

echo "===== MD PIPELINE DONE ====="
