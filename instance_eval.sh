export CUDA_VISIBLE_DEVICES=0,1

# VALPATH="../upar_challenge/data/UPAR_dataset/Train_Market1501_PA100k_PETA_RAP2_test_Market1501_PA100k_PETA_RAP2_test.txt"

VALNAMES="Train_Market1501_PA100k_PETA_RAP2_test_Market1501_PA100k_PETA_RAP2_test.txt Train_Market1501_PA100k_PETA_RAP2_test_Market1501_test.txt Train_Market1501_PA100k_PETA_RAP2_test_PA100k_test.txt Train_Market1501_PA100k_PETA_RAP2_test_PETA_test.txt Train_Market1501_PA100k_PETA_RAP2_test_RAP2_test.txt"

for VALNAME in $VALNAMES; do
    VALPATH="../upar_challenge/data/UPAR_dataset/$VALNAME"
    public_args="-o Arch.name=CSWinTransformer_large_224 -o DataLoader.Eval.dataset.cls_label_path=$VALPATH -o DataLoader.Eval.sampler.batch_size=32 -o Global.epochs=60 -o Global.checkpoints=None -o Global.use_visualdl=True -o Arch.pretrained=True -o Global.output_dir=output/UPAR_dataset -o Metric.Eval.0.ATTRMetric.Pertinence=False"

    yaml_dir="./ppcls/configs/PULC/person_attribute"

    loss_types="None MLL MAA MAA_01 MAA_02 MAA_03 MAA_04 MAA_05 MAA_06 MAA_07 MAA_08 MAA_09"
    # loss_types="None MLL MAA MAA_01 MAA_04 MAA_07"
    # loss_types="MAA_02 MAA_03 MAA_05 MAA_06 MAA_08 MAA_09"

    echo $loss_type


    for loss_type in $loss_types; do
        echo -e "\nloss_type: $loss_type"
        weight_path="output/Train_Market1501_PA100k_PETA_RAP2_test_Market1501_PA100k_PETA_RAP2-$loss_type/CSWinTransformer_large_224/epoch_60"
        echo -e "weight_path: $weight_path"
        yaml_path=$yaml_dir/CSwinTransformer_patch4_window7_224-UPAR-$loss_type.yaml
        echo -e "yaml_path: $yaml_path\n"
        sleep 3
        python3 -m paddle.distributed.launch \
            --gpus="0,1" \
            tools/eval.py \
                -c  $yaml_path \
                -o Global.pretrained_model=$weight_path \
                $public_args
    done
done
