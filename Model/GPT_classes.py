import torch
import torch.nn as nn
from torch.utils.data import DataLoader , Dataset
import torch.optim as optim
from math import sin , cos


device = "cuda"
#THE GPT ARCHITECTURE
#THE GPT ARCHITECTURE
#added dropout new architecture

class masked_multihead(nn.Module):

    def __init__(self,input_size,Mheads): #refering to the dimension of the embedding (using 1024 , 96 for testing)
        super().__init__()

        self.input_size = input_size
        self.Mheads = Mheads # number of attention mechanisms used
         
        self.out = self.input_size//self.Mheads
        self.rdk = torch.sqrt(torch.tensor(self.out)) #sqrt of the embedding dimension

        #updated to nn.parameterlist due to use of nn.parameter values in the list(as per pytorch documentation)
        #now the parameters should respond to to(device)
        self.qm = nn.ParameterList([nn.Parameter(torch.empty(self.input_size,self.out),requires_grad = True) for i in range(self.Mheads)])   # using list and loop
        self.km = nn.ParameterList([nn.Parameter(torch.empty(self.input_size,self.out),requires_grad = True) for i in range(self.Mheads)])    #using nn.parameter , might use nn.linear if needed
        self.vm = nn.ParameterList([nn.Parameter(torch.empty(self.input_size,self.out),requires_grad = True) for i in range(self.Mheads)])

        self.final_weight = nn.Linear(self.input_size,self.input_size)
        #xavier initialization for the transformer

        for q,k,v in zip(self.qm,self.km,self.vm):
            nn.init.xavier_uniform_(q)
            nn.init.xavier_uniform_(k)
            nn.init.xavier_uniform_(v)

        self.softmax = nn.Softmax(dim=-1)

    def forward(self,embedding):
        final_embed = []

        #using the formula [(q.kt)/sqrt(dk)].v

        for q,k,v in zip(self.qm,self.km,self.vm):

            q_embed = torch.matmul(embedding,q.to(embedding.device))
            k_embed = torch.matmul(embedding,k.to(embedding.device))
            v_embed = torch.matmul(embedding,v.to(embedding.device)) 


            dot_product = torch.matmul(q_embed , k_embed.transpose(-2,-1))
            dot_product /= self.rdk

            
            mask = torch.triu(torch.ones_like(dot_product,device = embedding.device),diagonal=1).bool().to(embedding.device) 
            dot_product = dot_product.masked_fill(mask,float('-inf')).to(embedding.device)
            
            dot_product = self.softmax(dot_product).to(embedding.device) 
            final_embed.append(torch.matmul(dot_product , v_embed)) 

        batch = final_embed[0].size(0)
        divided_dim = final_embed[0].size(-2)
        final_tensor = torch.empty(batch,divided_dim,0,device=embedding.device)

        for embed in final_embed:
            final_tensor = torch.cat([final_tensor,embed],dim = -1)

        final_output = self.final_weight(final_tensor).to(embedding.device) 

        return final_output

#GPT structure

class GPT(nn.Module):
    def __init__(self,dim,Mheads):
        super().__init__()


        self.masked_head = masked_multihead(dim,Mheads)

        self.layernorm1 = nn.LayerNorm(dim)

        self.layernorm2 = nn.LayerNorm(dim)

        self.feed_forward = nn.Sequential(
            nn.Linear(dim,dim*4),
            nn.ReLU(),
            nn.Dropout(p=0.4),
            nn.Linear(dim*4,dim)
                      )

    def forward(self,embed):

        masked = self.masked_head(embed)

        add1 = embed + masked
        norm1 = self.layernorm1(add1)

        feed_forward = self.feed_forward(norm1)

        add2 = norm1 + feed_forward

        norm2 = self.layernorm2(add2)

        return norm2



# Entire gpt with given amount of blocks

class main_GPT(nn.Module):
    def __init__(self,vocab,dim,Mheads,GPT_heads):
        super().__init__()
        self.dim = dim
        self.vocab = vocab
        self.device = device
        self.gpt_amount = GPT_heads
        self.Linear = nn.Sequential(
            nn.Linear(dim,vocab)
        )
        
        #paramtered list for backpropogation
        self.GPTS = nn.ParameterList([GPT(dim,Mheads) for i in range(self.gpt_amount)])

        self.embedding = nn.Embedding(vocab,dim)

    def positional_encoding(self,embedding):
        positional_encodding = []

        elements = int(embedding.size(-2))
        items = int(embedding.size(-1)/2)

        for element in range(elements):
            for i in range(items):

                sine = sin((element)/(10000**(2*i/self.dim)))
                positional_encodding.append(sine)
                cosine = cos((element)/(10000**(2*i/self.dim)))
                positional_encodding.append(cosine)


        positional_encodding = torch.tensor(positional_encodding,dtype = embedding.dtype,device = embedding.device).reshape(-1,element+1,items*2)

        return positional_encodding



    def forward(self,input):

        in_value = self.embedding(input) 

        in_value += self.positional_encoding(in_value)
        
        out = in_value
        for GPT in self.GPTS:
            out = GPT(out)

        final_output = self.Linear(out)


        return final_output


    
#Tokenizer

#tokenizing the sentences
class token():
    def __init__(self,data,size):
        self.data = data["sentences"]
        self.eng = {"<sos>":0,"<null>":1,"<eos>":2}
        self.size = size-1
        self.data_tensors = []
    def processing(self):
        processed_val =  0
        processed_list = []
        for num,sent in enumerate(self.data):
            if num > self.size:
                break
            processed_val = sent.lower()
            processed_list += sent.split()
            
        for val in processed_list:
            if val not in self.eng:
                self.eng[val] = len(self.eng)

    def conversion(self):
        for num,sent in enumerate(self.data):
            temp = ["<sos>"]
            if num > self.size:
                break

            s = sent.lower().split()
            temp += s

            for val in range(len(temp)):
                if temp[val] in self.eng:
                    temp[val] = self.eng[temp[val]]
                else:
                    temp[val] = self.eng["<null>"]
            while(len(temp)<260):  # 260 is selected length of the sentences for the bigger dataset
                temp.append(self.eng["<null>"])

            temp.append(self.eng["<eos>"])
            self.data_tensors.append(temp)

        return torch.tensor(self.data_tensors)

    def dict_size(self):
        return len(self.eng)

    def get_dictionary(self):
        return self.eng




#actual inference code

class inference:
    def __init__(self,model : main_GPT , input_string :str , dictionary : dict):
        self.model = model
        self.dictionary = dictionary
        self.context_list = input_string.lower().split()
        self.translation = {}



        #Remove the below line if not needed
        print(self.context_list)
        #This prints what value goes in the transformer , only needed for testing remove during actual use.




        for value , key in enumerate(self.dictionary):
            self.translation[value] = key

        for item in range(len(self.context_list)):
            if self.context_list[item] in self.dictionary.keys():
                self.context_list[item] = self.dictionary[self.context_list[item]]
            else:
                self.context_list[item] = self.dictionary["<null>"]

        start = [dictionary["<sos>"]]

        self.context_list = start + self.context_list

        print(self.context_list)

    def generate_token(self,topk,temp :int = 1 , max_words: int = 50 ):
        with torch.no_grad():
            for i in range(max_words):
                input = torch.tensor(self.context_list)
                input = input.reshape(1,-1)
                output = self.model(input)
                output = self.temperature(output,topk,temp) #0.114 1
                result = [output[:].argmax(dim=-1).item()]
                #result = [output[0,-1,:].argmax(dim=-1).item()]
                self.context_list = self.context_list + result
                if (result[0] == 2):
                    break
        return self.context_list

    def token_to_word(self,next_line : int = 10):
        for num,item in enumerate(self.context_list):
            if  num > 0 and self.translation[item] !='<eos>':    
                print(self.translation[item],end=" ")
            if( num % next_line == 0):
                print("\n")
            

    def temperature(self ,logits,topk ,temp = 1.0):
        #logits = torch.log(logits)
        logits = torch.topk(logits[0,-1,:],topk,dim=-1).values

        exp_pred = torch.exp(logits/temp)
        exp_pred = exp_pred/torch.sum(exp_pred)
        exp_pred = torch.flatten(exp_pred)

        multinomial = torch.multinomial(exp_pred,exp_pred.size(-1))
        multinomial = multinomial.view(logits.shape).to(torch.float32)
        return multinomial


    def final_generation(self,topk = 100,temp :int = 1 , max_words: int = 50,next_line : int = 10):
        self.generate_token(topk,temp,max_words)
        self.token_to_word(next_line)