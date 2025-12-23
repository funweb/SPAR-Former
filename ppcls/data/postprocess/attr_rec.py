# copyright (c) 2022 PaddlePaddle Authors. All Rights Reserve.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
import numpy as np
import paddle
import paddle.nn.functional as F


class VehicleAttribute(object):
    def __init__(self, color_threshold=0.5, type_threshold=0.5):
        self.color_threshold = color_threshold
        self.type_threshold = type_threshold
        self.color_list = [
            "yellow", "orange", "green", "gray", "red", "blue", "white",
            "golden", "brown", "black"
        ]
        self.type_list = [
            "sedan", "suv", "van", "hatchback", "mpv", "pickup", "bus",
            "truck", "estate"
        ]

    def __call__(self, x, file_names=None):
        if isinstance(x, dict):
            x = x['logits']
        assert isinstance(x, paddle.Tensor)
        if file_names is not None:
            assert x.shape[0] == len(file_names)
        x = F.sigmoid(x).numpy()

        # postprocess output of predictor
        batch_res = []
        for idx, res in enumerate(x):
            res = res.tolist()
            label_res = []
            color_idx = np.argmax(res[:10])
            type_idx = np.argmax(res[10:])
            print(color_idx, type_idx)
            if res[color_idx] >= self.color_threshold:
                color_info = f"Color: ({self.color_list[color_idx]}, prob: {res[color_idx]})"
            else:
                color_info = "Color unknown"

            if res[type_idx + 10] >= self.type_threshold:
                type_info = f"Type: ({self.type_list[type_idx]}, prob: {res[type_idx + 10]})"
            else:
                type_info = "Type unknown"

            label_res = f"{color_info}, {type_info}"

            threshold_list = [self.color_threshold
                              ] * 10 + [self.type_threshold] * 9
            pred_res = (np.array(res) > np.array(threshold_list)
                        ).astype(np.int8).tolist()
            batch_res.append({
                "attr": label_res,
                "pred": pred_res,
                "file_name": file_names[idx]
            })
        return batch_res



class PersonAttribute(object):
    def __init__(self,
                 threshold=0.5,
                 glasses_threshold=0.3,
                 hold_threshold=0.6):
        self.threshold = threshold
        self.glasses_threshold = glasses_threshold
        self.hold_threshold = hold_threshold

    def __call__(self, x, file_names=None):
        if isinstance(x, dict):
            x = x['logits']
        assert isinstance(x, paddle.Tensor)
        if file_names is not None:
            assert x.shape[0] == len(file_names)
        x = F.sigmoid(x).numpy()

        # postprocess output of predictor
        age_list = ['AgeLess18', 'Age18-60', 'AgeOver60']
        direct_list = ['Front', 'Side', 'Back']
        bag_list = ['HandBag', 'ShoulderBag', 'Backpack']
        upper_list = ['UpperStride', 'UpperLogo', 'UpperPlaid', 'UpperSplice']
        lower_list = [
            'LowerStripe', 'LowerPattern', 'LongCoat', 'Trousers', 'Shorts',
            'Skirt&Dress'
        ]
        batch_res = []
        for idx, res in enumerate(x):
            res = res.tolist()
            label_res = []
            # gender 
            gender = 'Female' if res[22] > self.threshold else 'Male'
            label_res.append(gender)
            # age
            age = age_list[np.argmax(res[19:22])]
            label_res.append(age)
            # direction 
            direction = direct_list[np.argmax(res[23:])]
            label_res.append(direction)
            # glasses
            glasses = 'Glasses: '
            if res[1] > self.glasses_threshold:
                glasses += 'True'
            else:
                glasses += 'False'
            label_res.append(glasses)
            # hat
            hat = 'Hat: '
            if res[0] > self.threshold:
                hat += 'True'
            else:
                hat += 'False'
            label_res.append(hat)
            # hold obj
            hold_obj = 'HoldObjectsInFront: '
            if res[18] > self.hold_threshold:
                hold_obj += 'True'
            else:
                hold_obj += 'False'
            label_res.append(hold_obj)
            # bag
            bag = bag_list[np.argmax(res[15:18])]
            bag_score = res[15 + np.argmax(res[15:18])]
            bag_label = bag if bag_score > self.threshold else 'No bag'
            label_res.append(bag_label)
            # upper
            upper_res = res[4:8]
            upper_label = 'Upper:'
            sleeve = 'LongSleeve' if res[3] > res[2] else 'ShortSleeve'
            upper_label += ' {}'.format(sleeve)
            for i, r in enumerate(upper_res):
                if r > self.threshold:
                    upper_label += ' {}'.format(upper_list[i])
            label_res.append(upper_label)
            # lower
            lower_res = res[8:14]
            lower_label = 'Lower: '
            has_lower = False
            for i, l in enumerate(lower_res):
                if l > self.threshold:
                    lower_label += ' {}'.format(lower_list[i])
                    has_lower = True
            if not has_lower:
                lower_label += ' {}'.format(lower_list[np.argmax(lower_res)])

            label_res.append(lower_label)
            # shoe
            shoe = 'Boots' if res[14] > self.threshold else 'No boots'
            label_res.append(shoe)

            threshold_list = [0.5] * len(res)
            threshold_list[1] = self.glasses_threshold
            threshold_list[18] = self.hold_threshold
            pred_res = (np.array(res) > np.array(threshold_list)
                        ).astype(np.int8).tolist()

            batch_res.append({"attributes": label_res, "output": pred_res})
        return batch_res


"""
Category	Binary Attributes
age
	0	Age-Young,
	1	Age-Adult,
	2	Age-Old,
Gender
	3	Gender-Female,
Hair_length
	4	Hair-Length-Short,
	5	Hair-Length-Long,
	6	Hair-Length-Bald,
UpperBody-Length
	7	UpperBody-Length-Short,
UpperBody-Color
	8	UpperBody-Color-Black,
	9	UpperBody-Color-Blue,
	10	UpperBody-Color-Brown,
	11	UpperBody-Color-Green,
	12	UpperBody-Color-Grey,
	13	UpperBody-Color-Orange,
	14	UpperBody-Color-Pink,
	15	UpperBody-Color-Purple,
	16	UpperBody-Color-Red,
	17	UpperBody-Color-White,
	18	UpperBody-Color-Yellow,  # "UpperBody-Color-Mixture",
	19	UpperBody-Color-Other,  # "UpperBody-Color-Unknown",
LowerBody-Length
	20	LowerBody-Length-Short,
LowerBody-Color
	21	LowerBody-Color-Black,
	22	LowerBody-Color-Blue,
	23	LowerBody-Color-Brown,
	24	LowerBody-Color-Green,
	25	LowerBody-Color-Grey,
	26	LowerBody-Color-Orange,
	27	LowerBody-Color-Pink,
	28	LowerBody-Color-Purple,
	29	LowerBody-Color-Red,
	30	LowerBody-Color-White,
	31	LowerBody-Color-Yellow,  # "LowerBody-Color-Mixture",
	32	LowerBody-Color-Other,  # "LowerBody-Color-Unknown",
LowerBody-Type
	33	LowerBody-Type-Trousers&Shorts,
	34	LowerBody-Type-Skirt&Dress,
Accessory-Backpack
	35	Accessory-Backpack,
Accessory-Bag
	36	Accessory-Bag,
Accessory-Glasses
	37	Accessory-Glasses-Normal,
	38	Accessory-Glasses-Sun,
Accessory-Hat
	39	Accessory-Hat
"""
class PersonAttribute_UPAR(object):
    def __init__(self,
                 threshold=0.5,
                 UpperBody_Length_Short_threshold=0.5,
                 LowerBody_Length_Short_threshold=0.5,
                 LowerBody_Type_Skirt_Dress_threshold=0.5,
                 bag_threshold=0.5,
                 glasses_threshold=0.3,
                 hold_threshold=0.6):
        self.UpperBody_Length_Short_threshold = UpperBody_Length_Short_threshold
        self.LowerBody_Length_Short_threshold = LowerBody_Length_Short_threshold
        self.LowerBody_Tpye_Skirt_Dress_threshold = LowerBody_Type_Skirt_Dress_threshold
        self.bag_threshold = bag_threshold
        self.threshold = threshold
        self.glasses_threshold = glasses_threshold
        self.hold_threshold = hold_threshold

    def __call__(self, x, file_names=None):
        if isinstance(x, dict):
            x = x['logits']
        assert isinstance(x, paddle.Tensor)
        if file_names is not None:
            assert x.shape[0] == len(file_names)
        x = F.sigmoid(x).numpy()

        # postprocess output of predictor
        age_list = ['Age-Young', 'Age-Adult', 'Age-Old']  # 0:3
        # Gender-Female  # 3
        hair_list = ['Hair-Length-Short', 'Hair-Length-Long', 'Hair-Length-Bald']  #4:7
        # UpperBody-Length-Short # 7
        upper_list = ['Black', 'Blue', 'Brown', 'Green', 'Grey', 'Orange', 'Pink', 'Purple', 'Red', 'White', 'Yellow', 'Other']  # 8:20
        # LowerBody-Length-Short # 20
        lower_list = ['Black', 'Blue', 'Brown', 'Green', 'Grey', 'Orange', 'Pink', 'Purple', 'Red', 'White', 'Yellow', 'Other']  # 21:33
        lower_type_list = ['LowerBody-Type-Trousers&Shorts', 'LowerBody-Type-Skirt&Dress']  # 33:35
        bag_list = ['Accessory-Backpack', 'Accessory-Bag']  # 35:37
        glasses_list = ['Accessory-Glasses-Normal', 'Accessory-Glasses-Sun']  # 37:39
        # Accessory-Hat # 39        
        
        # age_list = ['AgeLess18', 'Age18-60', 'AgeOver60']
        # direct_list = ['Front', 'Side', 'Back']
        # bag_list = ['HandBag', 'ShoulderBag', 'Backpack']
        # upper_list = ['UpperStride', 'UpperLogo', 'UpperPlaid', 'UpperSplice']
        # lower_list = [
        #     'LowerStripe', 'LowerPattern', 'LongCoat', 'Trousers', 'Shorts',
        #     'Skirt&Dress'
        # ]
        batch_res = []
        for idx, res in enumerate(x):
            res = res.tolist()
            label_res = []
            # age
            age = age_list[np.argmax(res[0:3])]
            label_res.append(age+f" {round(res[0:3][np.argmax(res[0:3])], 2)}")
            # gender 
            gender = 'Female' if res[3] > self.threshold else 'Male'
            label_res.append(gender+f" {round(res[3], 2)}")
            # hair 
            direction = hair_list[np.argmax(res[4:7])]
            label_res.append(direction+f" {round(res[4:7][np.argmax(res[4:7])], 2)}")
            # UpperBody-Length-Short
            UpperBody_Length_Short = 'UpperBody: Short' if res[7] > self.UpperBody_Length_Short_threshold else 'UpperBody: Length'
            label_res.append(UpperBody_Length_Short+f"{ round(res[7], 2)}")
            # UpperBody-Color
            upper_res = res[8:20]
            UpperBody_Color_list = ['UpperBody-Color:']
            UpperBody_Color_list_flag = False  # 用于标记是否在颜色范围之内
            for i, r in enumerate(upper_res):
                if r > self.threshold:
                    UpperBody_Color_list_flag = True
                    UpperBody_Color_list.append('  {} {}'.format(upper_list[i], round(r, 2)))
            if UpperBody_Color_list_flag == False:
                UpperBody_Color_list.append('  {}'.format('Other'))
            label_res = label_res+UpperBody_Color_list
            # LowerBody-Length-Short
            LowerBody_Length_Short = 'LowerBody: Short' if res[20] > self.LowerBody_Length_Short_threshold else 'LowerBody: Length'
            label_res.append(LowerBody_Length_Short+f"{ round(res[20], 2)}")
            # LowerBody-Color            
            upper_res = res[21:33]
            LowerBody_Color_list = ['LowerBody-Color:']
            LowerBody_Color_list_flag = False  # 用于标记是否在颜色范围之内
            for i, r in enumerate(upper_res):
                if r > self.threshold:
                    LowerBody_Color_list_flag = True
                    LowerBody_Color_list.append('  {} {}'.format(lower_list[i], round(r, 2)))
            if LowerBody_Color_list_flag == False:
                LowerBody_Color_list.append('  {}'.format('Other'))
            label_res = label_res+LowerBody_Color_list
            
            # LowerBody-Type
            LowerBody_Type_Skirt_Dress = 'Skirt&Dress' if res[34] > res[33] else 'Trousers&Shorts'
            label_res.append(LowerBody_Type_Skirt_Dress+f"{ round(res[33:35][np.argmax(res[33:35])], 2)}")
            # bag
            bag = bag_list[np.argmax(res[35:37])]
            bag_score = res[15 + np.argmax(res[35:37])]
            bag_label = bag if bag_score > self.bag_threshold else 'No bag'
            label_res.append(bag_label+f" {round(res[35:37][np.argmax(res[35:37])], 2)}")
            # glasses
            glasses = glasses_list[np.argmax(res[37:39])]
            glasses_score = res[37 + np.argmax(res[37:39])]
            glasses_label = glasses if glasses_score > self.glasses_threshold else 'No glasses'
            label_res.append(glasses_label+f" {round(res[37:39][np.argmax(res[37:39])], 2)}")
            # hat
            hat = 'Hat: '
            if res[39] > self.threshold:
                hat += 'True'
            else:
                hat += 'False'
            label_res.append(hat+f" {round(res[39], 2)}")
            
            # pred

            threshold_list = [0.5] * len(res)
            # threshold_list[1] = self.glasses_threshold
            # threshold_list[18] = self.hold_threshold
            pred_res = (np.array(res) > np.array(threshold_list)
                        ).astype(np.int8).tolist()

            batch_res.append({"attributes": label_res, "output": pred_res})
        return batch_res

