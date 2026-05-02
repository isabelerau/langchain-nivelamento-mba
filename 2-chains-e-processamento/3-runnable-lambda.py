from langchain_core.runnables import RunnableLambda

def parse_number(text:str) -> int:
    return int(text.strip())


#variavel que recebe o RunnableLambda
#um lambda é uma função anônima que pode ser passada como argumento para outra função
parse_number_runnable = RunnableLambda(parse_number)

print(parse_number_runnable.invoke("  42  "))