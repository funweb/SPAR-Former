loss_types="MAA_02 MAA_03 MAA_05 MAA_06 MAA_08 MAA_09"

for loss_type in $loss_types; do
    echo -e "\nloss_type: $loss_type"
    mkdir -p ./output/Train_Market1501_PA100k_PETA_RAP2_test_Market1501_PA100k_PETA_RAP2-$loss_type/CSWinTransformer_large_224/
    scp -P 20009 -r liyang@210.40.56.85:/home/liyang/project/code/Paddle_attribute/PaddleClas/output/Train_Market1501_PA100k_PETA_RAP2_test_Market1501_PA100k_PETA_RAP2-$loss_type/CSWinTransformer_large_224/epoch_60* ./output/Train_Market1501_PA100k_PETA_RAP2_test_Market1501_PA100k_PETA_RAP2-$loss_type/CSWinTransformer_large_224/
    scp -P 20009 -r liyang@210.40.56.85:/home/liyang/project/code/Paddle_attribute/PaddleClas/output/Train_Market1501_PA100k_PETA_RAP2_test_Market1501_PA100k_PETA_RAP2-$loss_type/CSWinTransformer_large_224/vdl ./output/Train_Market1501_PA100k_PETA_RAP2_test_Market1501_PA100k_PETA_RAP2-$loss_type/CSWinTransformer_large_224/
    scp -P 20009 -r liyang@210.40.56.85:/home/liyang/project/code/Paddle_attribute/PaddleClas/output/Train_Market1501_PA100k_PETA_RAP2_test_Market1501_PA100k_PETA_RAP2-$loss_type/CSWinTransformer_large_224/train.log ./output/Train_Market1501_PA100k_PETA_RAP2_test_Market1501_PA100k_PETA_RAP2-$loss_type/CSWinTransformer_large_224/
done
