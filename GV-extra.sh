source ./LY_cus/tools/eval_paddleclas.sh


function eval_methods(){
    LOSS_FLAG=$1
    DATASET_NAME_train=$2
    DATASET_NAME_test=$3
    Pertinence=$4

    # https://github.com/PaddlePaddle/PaddleClas/blob/27b3591b36f5def1f8a385f9fadfbcd2e4741431/ppcls/arch/backbone/model_zoo/cswin_transformer.py
    train_paddleclas CSwinTransformer_patch4_window7_224-UPAR-$LOSS_FLAG.yaml CSWinTransformer_large_224 $DATASET_NAME_train $DATASET_NAME_test $LOSS_FLAG $Pertinence
    train_paddleclas CSwinTransformer_patch4_window7_224-UPAR-$LOSS_FLAG.yaml CSWinTransformer_base_224 $DATASET_NAME_train $DATASET_NAME_test $LOSS_FLAG $Pertinence
    train_paddleclas CSwinTransformer_patch4_window7_224-UPAR-$LOSS_FLAG.yaml CSWinTransformer_tiny_224 $DATASET_NAME_train $DATASET_NAME_test $LOSS_FLAG $Pertinence

    train_paddleclas CSwinTransformer_patch4_window7_384-UPAR-$LOSS_FLAG.yaml CSWinTransformer_large_384 $DATASET_NAME_train $DATASET_NAME_test $LOSS_FLAG $Pertinence
    train_paddleclas CSwinTransformer_patch4_window7_384-UPAR-$LOSS_FLAG.yaml CSWinTransformer_base_384 $DATASET_NAME_train $DATASET_NAME_test $LOSS_FLAG $Pertinence
    train_paddleclas CSwinTransformer_patch4_window7_384-UPAR-$LOSS_FLAG.yaml CSWinTransformer_tiny_384 $DATASET_NAME_train $DATASET_NAME_test $LOSS_FLAG $Pertinence

    # https://github.com/PaddlePaddle/PaddleClas/blob/27b3591b36f5def1f8a385f9fadfbcd2e4741431/ppcls/arch/backbone/legendary_models/mobilenet_v3.py
    train_paddleclas MobileNetV3-UPAR-$LOSS_FLAG.yaml MobileNetV3_small_x1_0 $DATASET_NAME_train $DATASET_NAME_test $LOSS_FLAG $Pertinence

    # https://github.com/PaddlePaddle/PaddleClas/blob/27b3591b36f5def1f8a385f9fadfbcd2e4741431/ppcls/arch/backbone/model_zoo/mobilevit.py
    train_paddleclas MobileViT-UPAR-$LOSS_FLAG.yaml MobileViT_XXS $DATASET_NAME_train $DATASET_NAME_test $LOSS_FLAG $Pertinence
    train_paddleclas MobileViT-UPAR-$LOSS_FLAG.yaml MobileViT_XS $DATASET_NAME_train $DATASET_NAME_test $LOSS_FLAG $Pertinence
    train_paddleclas MobileViT-UPAR-$LOSS_FLAG.yaml MobileViT_S $DATASET_NAME_train $DATASET_NAME_test $LOSS_FLAG $Pertinence

    # https://github.com/PaddlePaddle/PaddleClas/blob/27b3591b36f5def1f8a385f9fadfbcd2e4741431/ppcls/arch/backbone/legendary_models/pp_lcnet.py#L185
    train_paddleclas PPLCNet_x1_0-UPAR-$LOSS_FLAG.yaml PPLCNet_x1_0 $DATASET_NAME_train $DATASET_NAME_test $LOSS_FLAG $Pertinence

    # https://github.com/PaddlePaddle/PaddleClas/blob/27b3591b36f5def1f8a385f9fadfbcd2e4741431/ppcls/arch/backbone/model_zoo/res2net_vd.py
    train_paddleclas Res2Net200_vd_26w_4s-UPAR-$LOSS_FLAG.yaml Res2Net200_vd_26w_4s $DATASET_NAME_train $DATASET_NAME_test $LOSS_FLAG $Pertinence

    # https://github.com/PaddlePaddle/PaddleClas/blob/27b3591b36f5def1f8a385f9fadfbcd2e4741431/ppcls/arch/backbone/legendary_models/resnet.py
    train_paddleclas ResNet-UPAR-$LOSS_FLAG.yaml ResNet34 $DATASET_NAME_train $DATASET_NAME_test $LOSS_FLAG $Pertinence
    train_paddleclas ResNet-UPAR-$LOSS_FLAG.yaml ResNet50 $DATASET_NAME_train $DATASET_NAME_test $LOSS_FLAG $Pertinence
    train_paddleclas ResNet-UPAR-$LOSS_FLAG.yaml ResNet101 $DATASET_NAME_train $DATASET_NAME_test $LOSS_FLAG $Pertinence
    train_paddleclas ResNet-UPAR-$LOSS_FLAG.yaml ResNet152 $DATASET_NAME_train $DATASET_NAME_test $LOSS_FLAG $Pertinence

    # https://github.com/PaddlePaddle/PaddleClas/blob/27b3591b36f5def1f8a385f9fadfbcd2e4741431/ppcls/arch/backbone/legendary_models/swin_transformer.py
    train_paddleclas SwinTransformer_patch4_window7_224-UPAR-$LOSS_FLAG.yaml SwinTransformer_tiny_patch4_window7_224 $DATASET_NAME_train $DATASET_NAME_test $LOSS_FLAG $Pertinence
    train_paddleclas SwinTransformer_patch4_window7_224-UPAR-$LOSS_FLAG.yaml SwinTransformer_base_patch4_window7_224 $DATASET_NAME_train $DATASET_NAME_test $LOSS_FLAG $Pertinence
    train_paddleclas SwinTransformer_patch4_window7_224-UPAR-$LOSS_FLAG.yaml SwinTransformer_large_patch4_window7_224 $DATASET_NAME_train $DATASET_NAME_test $LOSS_FLAG $Pertinence

    train_paddleclas SwinTransformer_patch4_window7_384-UPAR-$LOSS_FLAG.yaml SwinTransformer_base_patch4_window12_384 $DATASET_NAME_train $DATASET_NAME_test $LOSS_FLAG $Pertinence
    train_paddleclas SwinTransformer_patch4_window7_384-UPAR-$LOSS_FLAG.yaml SwinTransformer_large_patch4_window12_384 $DATASET_NAME_train $DATASET_NAME_test $LOSS_FLAG $Pertinence
}


LOSS_FLAG_ARRAY=(None MLL MAA_01 MAA_04 MAA_07 MAA)
# Pertinence_FLAG=(True False)
Pertinence_FLAG=(False True)

# 1. Train_Market1501_PA100k_PETA_RAP2_test_*
DATASET_NAME_train=Train_Market1501_PA100k_PETA_RAP2_test_Market1501_PA100k_PETA_RAP2
DATASET_NAME_test_list=(Train_Market1501_PA100k_PETA_RAP2_test_Market1501 Train_Market1501_PA100k_PETA_RAP2_test_PA100k Train_Market1501_PA100k_PETA_RAP2_test_PETA Train_Market1501_PA100k_PETA_RAP2_test_RAP2)

for Pertinence in "${Pertinence_FLAG[@]}"; do
    for DATASET_NAME_test in "${DATASET_NAME_test_list[@]}"; do
        for LOSS_FLAG in "${LOSS_FLAG_ARRAY[@]}"; do
            # LOSS_FLAG=$1
            # DATASET_NAME_train=$2
            # DATASET_NAME_test=$3
            eval_methods $LOSS_FLAG $DATASET_NAME_train $DATASET_NAME_test $Pertinence
        done
    done
done



# 2. all datasets from UPAR_dataset
DATASET_NAME_list=(Train_Market1501_PA100k_PETA_RAP2_test_Market1501_PA100k_PETA_RAP2 Train_Market1501_test_PA100k_PETA_RAP2 Train_PA100k_test_Market1501_PETA_RAP2 Train_PETA_test_Market1501_PA100k_RAP2 Train_RAP2_test_Market1501_PETA_PA100k Train_Market1501_PA100k_PETA_test_RAP2 Train_Market1501_PA100k_RAP2_test_PETA Train_Market1501_PETA_RAP2_test_PA100k Train_PA100k_PETA_RAP2_test_Market1501)
for Pertinence in "${Pertinence_FLAG[@]}"; do
    for DATASET_NAME in "${DATASET_NAME_list[@]}"; do
        for LOSS_FLAG in "${LOSS_FLAG_ARRAY[@]}"; do
            # LOSS_FLAG=$1
            # DATASET_NAME_train=$2
            # DATASET_NAME_test=$3
            eval_methods $LOSS_FLAG $DATASET_NAME $DATASET_NAME $Pertinence
        done
    done
done
