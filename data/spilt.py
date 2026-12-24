import random, sys, pathlib, math, textwrap
random.seed(2025)

records = pathlib.Path('salt.fasta').read_text().strip().split('>')[1:]
records = ['>'+r for r in records]

random.shuffle(records)
n = len(records)
n_train = int(n*0.8)
n_valid = int(n*0.1)

def write(fasta, name):
    pathlib.Path(name).write_text('\n'.join(fasta)+'\n')

write(records[:n_train], 'salt_train.fasta')
write(records[n_train:n_train+n_valid], 'salt_valid.fasta')
write(records[n_train+n_valid:], 'salt_test.fasta')