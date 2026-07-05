from Bio import SeqIO

input_path = "D:/ThirdYearsInHell/miniproject/GenExpressionCancerRNA/Homo_sapiens.GRCh38.dna.primary_assembly.fa"

for i, record in enumerate(SeqIO.parse(input_path, "fasta")):
    if i < 10:  # in thử 10 cái đầu
        print(record.id)
        print(record.description)
