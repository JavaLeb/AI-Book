import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import sqlparse

# 检查CUDA是否可用, 系统必须支持GPU, 并且安装了torch的cuda版本.
cuda = torch.cuda.is_available()
print('cuda=', cuda)

# CUDA可用内存.
available_memory = torch.cuda.get_device_properties(0).total_memory
print(f'available_memory={available_memory / 1024 / 1024 / 1024} GB')

# 加载SQLCoder模型.
model_name = r"E:/LLM/defog/sqlcoder-7b-2"
tokenizer = AutoTokenizer.from_pretrained(model_name)
load_float16 = True  # 是否以float16加载.
if load_float16:
    # if you have at least 15GB of GPU memory, run load the model in float16
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        trust_remote_code=True,
        torch_dtype=torch.float16,
        device_map="auto",
        use_cache=True,
    )
else:
    # else, load in 8 bits – this is a bit slower
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        trust_remote_code=True,
        # torch_dtype=torch.float16,
        load_in_8bit=True,
        device_map="auto",
        use_cache=True,
    )


def generate_query(table_metadata, question):
    # 读取提示模版.
    with open('prompt.md', 'r') as p:
        prompt = p.read()
    print(f'prompt={prompt}')
    updated_prompt = prompt.format(table_metadata_string=table_metadata, user_question=question)
    print(f'updated_prompt={updated_prompt}')
    inputs = tokenizer(updated_prompt, return_tensors="pt").to("cuda")
    generated_ids = model.generate(
        **inputs,
        num_return_sequences=1,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.eos_token_id,
        max_new_tokens=400,
        do_sample=False,
        num_beams=1,
    )
    outputs = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
    print('outputs=', outputs)
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    # empty cache so that you do generate more results w/o memory crashing
    # particularly important on Colab – memory management is much more straightforward
    # when running on an inference service
    return sqlparse.format(outputs[0].split("[SQL]")[-1], reindent=True)


question = "What was our revenue by product in the New York region last month?"
# 读取table schema.
with open('metadata.sql', 'r') as m:
    table_metadata_string = m.read()
generated_sql = generate_query(table_metadata_string, question)
print('generated_sql=', generated_sql)
