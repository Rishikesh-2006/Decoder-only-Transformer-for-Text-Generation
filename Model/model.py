import pandas as pd
import torch
from GPT_classes import token , main_GPT , inference
import pickle




#loading dictionary using pickle

my_dict = {}
with open(f"Model\wiki_dict (1).pkl","rb") as f:
    my_dict = pickle.load(f)

dict_size = len(my_dict)

#remove the print if needed only for testing
print("Dictionary length = ",dict_size)


#code for loading model and providing input 

loaded_model = main_GPT(dict_size,96,16,20)

loaded_model.load_state_dict(torch.load("Model\saved weights\llm_weight_wiki_epoch_6.path",weights_only=True))

loaded_model.eval().to("cpu")

text = "election"

generation = inference(model=loaded_model,input_string=text,dictionary=my_dict)

generation.final_generation(topk=75,temp = 0.55,max_words=100,next_line=10)
#you are free to change all the parameters of the above "final_generation funtion".

#NOTE: not all words are part of the training and may not exist in the dictionary may give <null>
# for example i am using a dummy sentence above with the word walking? not present in the dictionary so
# so it just replaces it with "null" token. Run the code and see for your self.


# if anything is not to the liking of the backend process or if you have a suggestion, please contact me.
#better versions may come soon