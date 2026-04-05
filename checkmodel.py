# -*- coding: utf-8 -*-
"""
Created on Sat Oct 22 15:31:57 2022

@author: tuann
"""
from torchsummary import summary
from models.modelM1 import ModelM1

model = ModelM1(n_class=5)

model = model.cuda()
print("model")
print(model)

# get the number of model parameters
print('Number of model parameters: {}'.format(
    sum([p.data.nelement() for p in model.parameters()])))

summary(model, (3, 224, 224))
#summary(model, (3, 32, 32))