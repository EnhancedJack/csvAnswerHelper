import streamlit as st
import pandas as pd
from util import analyzeCsv

def createChart(type,data):
    df = pd.DataFrame(data['data'],columns=data['columns'])
    df.set_index(data['columns'][0],inplace=True)
    if type =="bar":
        st.bar_chart(df)
    elif type == 'line':
        st.line_chart(df)
    elif type == 'scatter':
        st.scatter_chart(df)
st.title("CSV智能问答")
with st.sidebar:
    apiKey = st.text_input("请输入你的apenaiAPIkey",type='password')
    st.markdown('[获取DeepSeekAPIKEY](https://platform.deepseek.com/)')
file = st.file_uploader("请输入你要进行分析的csv文件",type='csv')
if file :
    st.session_state['df'] = pd.read_csv(file)
    with st.expander('原始数据'):
        st.dataframe(st.session_state['df'])
query = st.text_area("请输入你想要对此数据文件的操作，可以帮做分析数据，查看某些特定要求的记录，或者根据要求可视化数据").strip().replace("\n", " ")
button = st.button("生成回答")
if button:
    print("用户按下了生成按钮")
    if  not file:
        st.info("请上传您的csv文件")
        st.stop()
    elif not apiKey:
        st.info("请输入openaiapikey")
        st.stop()
    elif not query:
        st.info('请输入你要提的问题')
        st.stop()
    else:
        with st.spinner('AI正在思考中，请稍等...'):
            response = analyzeCsv(dapi_key=apiKey,query=query,df=st.session_state['df'])
        if 'answer' in response:
            st.write(response['answer'])
        elif 'table' in response:
            st.table(pd.DataFrame(response['table']['data'],columns=response['table']['columns']))
        elif 'bar' in response:
            createChart(type='bar',data=response['bar'])
        elif 'line' in response:
            createChart(type='line',data=response['line'])
        elif 'scatter' in response:
            createChart(type='scatter',data=response['scatter'])