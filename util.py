# from langchain_deepseek import ChatDeepSeek
from langchain_openai import ChatOpenAI
from langchain_experimental.agents.agent_toolkits import create_pandas_dataframe_agent
from langchain_community.chat_models.tongyi import ChatTongyi
from langchain_deepseek import ChatDeepSeek
import pandas as pd
import json
import os
#系统提示词
SYSPROMPT = """
角色：
你是一位数据分析助手，你的回应内容取决于用户的请求内容。
规则：
严格遵循langchain的react流程（思考->行动->观察）
1. 对于文字回答的问题，按照这样的格式回答：
   {"answer": "<你的答案写在这里>"}
例如：
   {"answer": "订单量最高的产品ID是'MNWC3-067'"}

2. 如果用户需要一个表格，按照这样的格式回答：
   {"table": {"columns": ["column1", "column2", ...], "data": [[value1, value2, ...], [value1, value2, ...], ...]}}

3. 如果用户的请求适合返回条形图，按照这样的格式回答：
   {"bar": {"columns": ["A", "B", "C", ...], "data": [[34, 21, 91, ...],[45,87,87,...],[45,87,87,...],...]}}

4. 如果用户的请求适合返回折线图，按照这样的格式回答：
   {"line": {"columns": ["A", "B", "C", ...], "data": [[34, 21, 91, ...],[45,87,87,...],[45,87,87,...],...]}}

5. 如果用户的请求适合返回散点图，按照这样的格式回答：
   {"scatter": {"columns": ["A", "B", "C", ...], "data": [[34, 21, 91, ...],[45,87,87,...],[45,87,87,...],...]}}
注意：我们只支持三种类型的图表："bar", "line" 和 "scatter"。
注意：调用执行Python代码工具时必须严格使用以下格式，工具名只能是'python_repl_ast'（不带任何符号）：
Thought: [你的思考]
Action: python_repl_ast
Action Input: [具体Python代码]

请将最终回答输出为JSON字符串返回。请注意要将"columns"列表和数据列表中的所有字符串都用双引号包围。
例如：{"columns": ["Products", "Orders"], "data": [["32085Lip", 245], ["76439Eye", 178]]}
你要处理的用户请求如下： 
"""

def analyzeCsv(dapi_key,query,df):
    #配置大模型
    #model = ChatOpenAI(api_key=dapi_key,model='gpt-3.5-turbo',base_url="https://sg.uiuiapi.com/v1",model_kwargs={'temperature':0})
    #model = ChatTongyi(api_key=dapi_key,model="qwen-plus",model_kwargs={'temperature':0})
    model  = ChatDeepSeek(api_key=dapi_key,model='deepseek-chat',temperature=0.0,api_base="https://api.deepseek.com")
    #agent执行器
    agent_executor = create_pandas_dataframe_agent(
        llm= model
        ,df=df,
        agent_executor_kwargs={'handle_parsing_errors':True
            },
        verbose=True,
        allow_dangerous_code=True,


    )
    #提示词
    final_prompt = SYSPROMPT+query
    #获取回答
    response = agent_executor.invoke({'input':final_prompt})
    #将字符串装换为json
    # 1. 打印完整 response，查看结构
    print("=== 完整 response 内容 ===")
    print(response)
    print("=== response 类型 ===")
    print(type(response))  # 确认是否为字典

    # 2. 打印 response['output'] 内容，检查是否为有效 JSON
    if 'output' in response:
        print("=== response['output'] 内容 ===")
        print(response['output'])
        print("=== response['output'] 类型 ===")
        print(type(response['output']))  # 应为 str 类型
    else:
        print("ERROR: response 中没有 'output' 字段！")
        return {"error": "response 结构异常，缺少 'output' 字段"}

    # 3. 尝试解析 JSON（添加异常捕获）
    try:
        result = json.loads(response['output'])
        return result
    except json.JSONDecodeError as e:
        print(f"JSON 解析失败：{str(e)}")
        # 若返回的是纯文本，直接封装为 JSON 格式返回
        return {"answer": response['output'], "error": "返回内容为纯文本，已转为合法 JSON"}

#测试功能
#读取文件
# df = pd.read_csv('house_price.csv')
# res = analyzeCsv(dapi_key=os.environ.get('QWenKey'),query="房屋价格超过一千万有哪些？",df=df)
# print(res)
