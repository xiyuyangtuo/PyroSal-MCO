#!/usr/bin/env bash
set -euo pipefail

# =========================================================
#  HMMER-based 漆酶序列筛选流程
# =========================================================

# ---------- 路径设置 ----------
WORKDIR="..."
TRAIN_FASTA="..."
DB_FASTA="..."        # 待筛选的大库
OUTDIR="${WORKDIR}/results_hmmer_filter_ncbi"
THREADS=8

mkdir -p "$OUTDIR"

echo "?? Step 1. 从已知漆酶构建 HMM 模型..."
hmmbuild "${OUTDIR}/laccase_model.hmm" "$TRAIN_FASTA"

echo "?? Step 2. 使用 HMM 搜索数据库..."
hmmsearch --cpu $THREADS \
  -E 1e-5 \
  --tblout "${OUTDIR}/hmmer_hits.txt" \
  "${OUTDIR}/laccase_model.hmm" \
  "$DB_FASTA" > "${OUTDIR}/hmmer_search.log"

echo "?? Step 3. 提取高可信命中 accession ID..."
grep -v "^#" "${OUTDIR}/hmmer_hits.txt" \
  | awk '$5 < 1e-5 {print $1}' > "${OUTDIR}/passed_ids.txt"

HIT_COUNT=$(wc -l < "${OUTDIR}/passed_ids.txt")
echo "? 获得 ${HIT_COUNT} 条潜在漆酶序列"

echo "?? Step 4. 从数据库提取对应序列..."
seqkit grep -f "${OUTDIR}/passed_ids.txt" "$DB_FASTA" \
  -o "${OUTDIR}/filtered_laccase_final.fasta"

FINAL_COUNT=$(grep -c "^>" "${OUTDIR}/filtered_laccase_final.fasta")
echo "? 最终保留 ${FINAL_COUNT} 条高可信漆酶候选序列"
echo "?? 输出目录: ${OUTDIR}"
