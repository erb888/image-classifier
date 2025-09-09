#!/usr/bin/env python
# coding: utf-8

# In[2]:


# default_exp app


# # CATs vs DOGS

# In[3]:


# export
from fastai.vision.all import *
import gradio as gr

def is_cat(x):
    return x[0].isupper()


# In[5]


# export 
learn = load_learner('model.pkl')

# In[7]:


# export
categories = ('dog', 'cat')

def classify_image(img):
    pred, idx, probs = learn.predict(img)
    return dict(zip(categories, map(float, probs)))

# In[9]:


# export 
image = gr.Image()
label = gr.Label()
examples = ['dogg.jpg', 'horse.jpg', 'cat.jpg']

intf = gr.Interface(fn=classify_image, inputs=image, outputs=label, examples=examples)
intf.launch(inline=False)



