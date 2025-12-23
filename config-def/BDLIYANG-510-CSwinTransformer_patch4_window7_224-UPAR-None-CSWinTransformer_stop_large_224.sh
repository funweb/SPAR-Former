export CUDA_VISIBLE_DEVICES=0,1,2,3

python -m paddle.distributed.launch \
    --gpus="0,1,2,3" \
    tools/train.py \
        -c ppcls/configs/ImageNet/CSWinTransformer/CSWinTransformer_stop_large_224-ImageNet1K-pre.yaml \
        -o DataLoader.Train.dataset.image_root=/home/liyang/project/code/Paddle_attribute/imagenet-object-localization-challenge/ILSVRC/Data/CLS-LOC \
        -o DataLoader.Train.dataset.cls_label_path=/home/liyang/project/code/Paddle_attribute/imagenet-object-localization-challenge/ILSVRC/Data/CLS-LOC/ImageNet1K_trainval.txt \
        -o DataLoader.Eval.dataset.image_root=/home/liyang/project/code/Paddle_attribute/imagenet-object-localization-challenge/ILSVRC/Data/CLS-LOC \
        -o DataLoader.Eval.dataset.cls_label_path=/home/liyang/project/code/Paddle_attribute/imagenet-object-localization-challenge/ILSVRC/Data/CLS-LOC/ImageNet1K_test.txt \
        -o Arch.name=CSWinTransformer_stop_large_224 \
        -o Global.epochs=12 \
        -o DataLoader.Train.sampler.batch_size=32 \
        -o DataLoader.Eval.sampler.batch_size=32 \
        -o Arch.pretrained=True
