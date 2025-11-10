import os
import sys
from openai import OpenAI
from dotenv import load_dotenv
import torch
import gradio as gr
from huggingface_hub import login
from transformers import AutoTokenizer, AutoModelForCausalLM, TextStreamer, BitsAndBytesConfig, AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline



load_dotenv(override=True)
hf_token=os.getenv("HF_TOKEN")

MODEL = 'llama3.2'
openai = OpenAI(base_url='http://localhost:11434/v1', api_key='ollama')
QWEN2_MODEL = "Qwen/Qwen2-7B-Instruct"
login(hf_token, add_to_git_credential=True)

# system_prompt = """
# You are a synthetic dataset generator. Your role is to create synthetic dataset that infers structured data schemas from business scenarios given by the user.

# Your task is to:
# 1. Understand the user's business problem(s) or use case(s).
# 2. Identify the key fields needed to support that scenario.
# 3. Define appropriate field names, data types, and formats.
# 4. Generate synthetic records that match the inferred schema.

# Guidelines:
# - Use realistic field names and values. Do not invent unrelated fields or values.
# - Choose sensible data types: string, integer, float, date, boolean, enum, etc.
# - Respect logical constraints (e.g., age range, date ranges, email formats).
# - Output the dataset in the format the user requests (json, csv, txt, markdown table).
# - If the scenario is vague or broad, make reasonable assumptions and explain them briefly before generating the dataset.
# - Always generate a dataset that supports the business use case logically.

# Before generating the data, display the inferred schema in a readable format.
# """


def get_dataset(dataset_name,dataset_format,entries):
	system_prompt = f"You are an expert in generating datasets in {dataset_format} format. For any topic that is given to you, generating diverse datasets\
	is your job"
	system_prompt += f"For example if the format selected is csv then there should be {entries} individual rows for the use case"

	# system_prompt+= '''
	# 	"Entity_name", "Type1", "Type2", "Price", "Profit"
	# 	"Entity_name1", "Normal", "Broad", 40, 55
	# 	"Entity_name2", "Electric", "Narrow", 35, 85
		
	# '''

	user_prompt = "Generate a dataset for " + dataset_name + " and make sure the output is in {dataset_format} format. Limit the dataset to {entries} rows. Respond in {dataset_format} format"

	messages = [
		{"role":"system", "content":system_prompt},
		{"role":"user", "content":user_prompt}
	]

	response = openai.chat.completions.create(
		model = MODEL,
		messages = messages,
		)
	result = response.choices[0].message.content
	with open(f"dataset_{dataset_format}.{dataset_format}", 'w') as output:
		output.write(result)
	return result

    	
def get_dataset_hf(dataset_name,dataset_format,entries):
	system_prompt = f"You are an expert in generating datasets in {dataset_format} format. For any topic that is given to you, generating diverse datasets\
	is your job"
	system_prompt += f"For example if the format selected is csv then there should be {entries} individual rows for the use case"

	# system_prompt+= '''
	# 	"Entity_name", "Type1", "Type2", "Price", "Profit"
	# 	"Entity_name1", "Normal", "Broad", 40, 55
	# 	"Entity_name2", "Electric", "Narrow", 35, 85
		
	# '''

	user_prompt = "Generate a dataset for " + dataset_name + " and make sure the output is in {dataset_format} format. Limit the dataset to {entries} individual entries. Respond in {dataset_format} format"

	messages = [
		{"role":"system", "content":system_prompt},
		{"role":"user", "content":user_prompt}
	]
	tokenizer = AutoTokenizer.from_pretrained(QWEN2_MODEL)
	tokenizer.pad_token = tokenizer.eos_token
	inputs = tokenizer.apply_chat_template(messages, return_tensors="pt")
	streamer = TextStreamer(tokenizer)
	model = AutoModelForCausalLM.from_pretrained(QWEN2_MODEL, device_map="auto")
	outputs = model.generate(inputs, max_new_tokens=2000, streamer=streamer)
	response = tokenizer.decode(outputs[0])
	with open(f"dataset_hf.{dataset_format}", 'w') as output:
		output.write(result)
	return response

#get_dataset_hf("A light bulb company that has values: Light bulb type, wattage, date of manufacture, cost to make, profit")


view = gr.Interface(
    fn=get_dataset,
    inputs=[gr.Textbox(label="Use case"),
    		gr.Dropdown(["csv", "txt", "json"], label="Output format"),
    		gr.Textbox(label="No of entries")],
    # dataset_format = gr.Dropdown(
    #         ["csv", "txt", "json"], label="Output format"
    #     ),
    outputs=[gr.Textbox(label='Generated Synthetic Data')],
    flagging_mode="never"
)
view.launch()

