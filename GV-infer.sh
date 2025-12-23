DATASET_NAME="Train_Market1501_PA100k_PETA_RAP2_test_Market1501_PA100k_PETA_RAP2-MAA_07"
method_list=(CSWinTransformer_large_224 CSWinTransformer_large_384 MobileViT_S MobileViT_XS MobileViT_XXS PPLCNet_x1_0 Res2Net200_vd_26w_4s ResNet101 ResNet50 SwinTransformer_large_patch4_window7_224 SwinTransformer_tiny_patch4_window7_224)
method_list=(CSWinTransformer_large_224)

for method in "${method_list[@]}"; do
    echo $method
    sleep 3
    CONFIG_YAML="./output_brief/$DATASET_NAME/$method/$DATASET_NAME-$method-config.yaml"
    MODEL_PATH="./output_brief/$DATASET_NAME/$method/epoch_60"
    # EXTRA_ARGS="-o Infer.infer_imgs=deploy/images/PULC/person_attribute/ -o Infer.PostProcess.name=PersonAttribute_UPAR -o Arch.pretrained=False"
    EXTRA_ARGS="-o Infer.infer_imgs=deploy/images/PULC/person_attribute/newdata -o Infer.PostProcess.name=PersonAttribute_UPAR -o Arch.pretrained=False"
    python tools/infer.py -c $CONFIG_YAML -o Global.pretrained_model=output/Train_Market1501_PA100k_PETA_RAP2_test_Market1501_PA100k_PETA_RAP2-MAA/CSWinTransformer_large_384/latest -o Infer.infer_imgs=deploy/images/PULC/person_attribute/newdata -o Infer.PostProcess.name=PersonAttribute_UPAR -o Arch.pretrained=False
    
done
