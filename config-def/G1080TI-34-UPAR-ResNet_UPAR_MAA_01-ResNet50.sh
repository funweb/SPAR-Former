source ./LY_cus/tools/train_paddleclas.sh


# 0. Train_Market1501_PA100k_PETA_RAP2_test_Market1501_PA100k_PETA_RAP2
echo -e "0. train_paddleclas \e[1;31mResNet-UPAR-MAA_01.yaml \e[1;32mResNet50 \e[1;33mTrain_Market1501_PA100k_PETA_RAP2_test_Market1501_PA100k_PETA_RAP2\e[0m"
train_paddleclas ResNet-UPAR-MAA_01.yaml ResNet50 Train_Market1501_PA100k_PETA_RAP2_test_Market1501_PA100k_PETA_RAP2

# 1. Train_Market1501_test_PA100k_PETA_RAP2
echo -e "1. train_paddleclas \e[1;31mResNet-UPAR-MAA_01.yaml \e[1;32mResNet50 \e[1;33mTrain_Market1501_test_PA100k_PETA_RAP2\e[0m"
train_paddleclas ResNet-UPAR-MAA_01.yaml ResNet50 Train_Market1501_test_PA100k_PETA_RAP2

# 2. Train_PA100k_test_Market1501_PETA_RAP2
echo -e "2. train_paddleclas \e[1;31mResNet-UPAR-MAA_01.yaml \e[1;32mResNet50 \e[1;33mTrain_PA100k_test_Market1501_PETA_RAP2\e[0m"
train_paddleclas ResNet-UPAR-MAA_01.yaml ResNet50 Train_PA100k_test_Market1501_PETA_RAP2

# 3. Train_PETA_test_Market1501_PA100k_RAP2
echo -e "3. train_paddleclas \e[1;31mResNet-UPAR-MAA_01.yaml \e[1;32mResNet50 \e[1;33mTrain_PETA_test_Market1501_PA100k_RAP2\e[0m"
train_paddleclas ResNet-UPAR-MAA_01.yaml ResNet50 Train_PETA_test_Market1501_PA100k_RAP2

# 4. Train_RAP2_test_Market1501_PETA_PA100k
echo -e "4. train_paddleclas \e[1;31mResNet-UPAR-MAA_01.yaml \e[1;32mResNet50 \e[1;33mTrain_RAP2_test_Market1501_PETA_PA100k\e[0m"
train_paddleclas ResNet-UPAR-MAA_01.yaml ResNet50 Train_RAP2_test_Market1501_PETA_PA100k

# 5. Train_Market1501_PA100k_PETA_test_RAP2
echo -e "5. train_paddleclas \e[1;31mResNet-UPAR-MAA_01.yaml \e[1;32mResNet50 \e[1;33mTrain_Market1501_PA100k_PETA_test_RAP2\e[0m"
train_paddleclas ResNet-UPAR-MAA_01.yaml ResNet50 Train_Market1501_PA100k_PETA_test_RAP2

# 6. Train_Market1501_PA100k_RAP2_test_PETA
echo -e "6. train_paddleclas \e[1;31mResNet-UPAR-MAA_01.yaml \e[1;32mResNet50 \e[1;33mTrain_Market1501_PA100k_RAP2_test_PETA\e[0m"
train_paddleclas ResNet-UPAR-MAA_01.yaml ResNet50 Train_Market1501_PA100k_RAP2_test_PETA

# 7. Train_Market1501_PETA_RAP2_test_PA100k
echo -e "7. train_paddleclas \e[1;31mResNet-UPAR-MAA_01.yaml \e[1;32mResNet50 \e[1;33mTrain_Market1501_PETA_RAP2_test_PA100k\e[0m"
train_paddleclas ResNet-UPAR-MAA_01.yaml ResNet50 Train_Market1501_PETA_RAP2_test_PA100k

# 8. Train_PA100k_PETA_RAP2_test_Market1501
echo -e "8. train_paddleclas \e[1;31mResNet-UPAR-MAA_01.yaml \e[1;32mResNet50 \e[1;33mTrain_PA100k_PETA_RAP2_test_Market1501\e[0m"
train_paddleclas ResNet-UPAR-MAA_01.yaml ResNet50 Train_PA100k_PETA_RAP2_test_Market1501


# note:
# 注意检查前4个，因为忘记更改，当训练 04 的时候不小心训练到了
