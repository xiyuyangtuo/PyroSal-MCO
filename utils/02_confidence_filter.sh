# 1. 提取置信度>0.9的序列
awk -F'[|=]' '
    /^>/ { 
           keep=0; 
           for(i=1;i<=NF;i++) if($i=="confidence" && $(i+1)+0>0.95) keep=1
         }
    keep{print}
' candidate.fa > candidate_highconf_0.95.fa

# 2. 看看留了多少条
grep -c '^>' candidate_highconf.fa
