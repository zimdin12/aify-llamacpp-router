#!/usr/bin/env bash
# Verify the downloaded weights are byte-exact, before anything is measured on them.
# A truncated or resumed-wrong GGUF can still load and still generate -- it just
# generates worse, which would be attributed to the quant rather than the transfer.
set -u
EXPECT_MODEL=28a03eb132c45a98d9493f0d51b5db57c38b376ec58e4892d3b441fd02128c86
EXPECT_MMPROJ=2e968a6af97ce35d8971890b257b9b7edabf20ad91450501fa53162a19ee33eb
MSYS_NO_PATHCONV=1 docker run --rm -v llama-models:/d alpine sh -c "
set -e
m=\$(sha256sum /d/models/RVN-IQ4_XS-multilingual-mtp.gguf | cut -d' ' -f1)
p=\$(sha256sum /d/models/mmproj-Qwen3.8-27B-Q8_0.gguf   | cut -d' ' -f1)
echo \"model  local=\$m\"
echo \"model  want =$EXPECT_MODEL\"
[ \"\$m\" = \"$EXPECT_MODEL\" ] && echo '  MODEL OK' || { echo '  MODEL MISMATCH'; exit 1; }
echo \"mmproj local=\$p\"
echo \"mmproj want =$EXPECT_MMPROJ\"
[ \"\$p\" = \"$EXPECT_MMPROJ\" ] && echo '  MMPROJ OK' || { echo '  MMPROJ MISMATCH'; exit 1; }
"
