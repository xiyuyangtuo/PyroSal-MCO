import pandas as pd
import os

def prepare_laccase_input(csv_path, fasta_out):

    try:
        # 读取 TSV 文件
        df = pd.read_csv(
            csv_path,
            sep='\t',              # TSV 文件必须使用制表符
            engine='python',       # 更稳定
            on_bad_lines='skip'    # 跳过异常行
        )

        print("检测到的列名：")
        print(df.columns.tolist())

        # 自动识别 ID 列
        id_candidates = [
            c for c in df.columns
            if 'entry' in c.lower()
            or 'id' in c.lower()
            or 'name' in c.lower()
        ]

        # 自动识别序列列
        seq_candidates = [
            c for c in df.columns
            if 'sequence' in c.lower()
            or 'seq' in c.lower()
        ]

        if not id_candidates:
            raise ValueError("未找到 ID 列")

        if not seq_candidates:
            raise ValueError("未找到 Sequence 列")

        id_col = id_candidates[0]
        seq_col = seq_candidates[0]

        print(f"\n使用 ID 列: {id_col}")
        print(f"使用 Sequence 列: {seq_col}")

        # 写入 FASTA
        with open(fasta_out, 'w') as f:

            for _, row in df.iterrows():

                seq = str(row[seq_col]).strip()

                # 跳过空序列
                if seq == 'nan' or len(seq) == 0:
                    continue

                # 去掉空格和换行
                seq = seq.replace(" ", "").replace("\n", "")

                f.write(f">{row[id_col]}\n")
                f.write(f"{seq}\n")

        print(f"\n✅ 已成功转换为 FASTA:")
        print(fasta_out)

        print("\n⚠️ 注意：")
        print("test1.py 需要 MSA（多序列比对）文件")
        print("请先使用 MAFFT 进行比对：")
        print(f"mafft --auto {fasta_out} > aligned.fasta")

    except Exception as e:
        print(f"\n❌ 处理出错:")
        print(e)

# 执行
csv_file = 'uniprotkb_laccase_2025_06_21 (2).tsv'
fasta_file = 'unipro_lac.fasta'

prepare_laccase_input(csv_file, fasta_file)