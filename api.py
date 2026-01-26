"""
API FastAPI para Predição de Desempenho de Alunos
Rota POST /predict recebe dados do aluno e retorna a predição (Abaixo de 60 ou Acima de 60)
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional
import joblib
import pandas as pd
import numpy as np
from pathlib import Path
from database import db

# Importar transformadores customizados
from transformers import SmartLabelEncoderTransformer, LabelEncoderTransformer

# Inicializar aplicação FastAPI
app = FastAPI(
    title="API de Predição de Desempenho Escolar",
    description="API para prever se o aluno ficará acima ou abaixo da nota média 60",
    version="1.0.0",
)

# Caminho para o modelo salvo
MODEL_PATH = Path(__file__).parent / "pipelines_salvos" / "pipeline_gb_class.joblib"

# Carregar modelo
try:
    modelo = joblib.load(MODEL_PATH)
    print(f"✅ Modelo carregado com sucesso: {MODEL_PATH}")
except FileNotFoundError:
    print(f"❌ Modelo não encontrado em: {MODEL_PATH}")
    modelo = None


# Schema Pydantic para validar entrada
class DadosAluno(BaseModel):
    """Schema dos dados do aluno para predição"""

    gender: str  # "male" ou "female"
    race_ethnicity: str  # "group A", "group B", "group C", "group D", "group E"
    parental_level_of_education: str  # "some high school", "high school", "some college", "associate's degree", "bachelor's degree", "master's degree"
    lunch: str  # "free/reduced" ou "standard"
    test_preparation_course: str  # "none" ou "completed"

    class Config:
        json_schema_extra = {
            "example": {
                "gender": "female",
                "race_ethnicity": "group B",
                "parental_level_of_education": "bachelor's degree",
                "lunch": "standard",
                "test_preparation_course": "completed",
            }
        }


class PredicaoResponse(BaseModel):
    """Schema da resposta de predição"""

    predicao: str  # "Abaixo de 60" ou "Acima de 60"
    probabilidade: float  # Probabilidade da predição (0.0 a 1.0)
    dados_entrada: dict  # Dados recebidos


@app.get("/", tags=["Info"])
def root():
    """Rota raiz com informações da API"""
    return {
        "mensagem": "Bem-vindo à API de Predição de Desempenho Escolar",
        "versao": "1.0.0",
        "endpoints": {
            "GET /": "Informações gerais da API",
            "GET /docs": "Documentação interativa (Swagger UI)",
            "POST /predict": "Fazer uma predição",
        },
    }


@app.post("/predict", response_model=PredicaoResponse, tags=["Predições"])
def predict(dados: DadosAluno):
    """
    Endpoint para fazer predição de desempenho do aluno.

    Recebe:
    - gender: "male" ou "female"
    - race_ethnicity: "group A", "group B", "group C", "group D", "group E"
    - parental_level_of_education: "some high school", "high school", "some college", "associate's degree", "bachelor's degree", "master's degree"
    - lunch: "free/reduced" ou "standard"
    - test_preparation_course: "none" ou "completed"

    Retorna:
    - predicao: "Abaixo de 60" ou "Acima de 60"
    - probabilidade: confiança da predição
    - dados_entrada: dados recebidos
    """

    if modelo is None:
        raise HTTPException(
            status_code=500,
            detail="Modelo não foi carregado. Verifique o arquivo do modelo.",
        )

    try:
        # Converter dados recebidos para DataFrame (formato esperado pelo modelo)
        df_entrada = pd.DataFrame(
            [
                {
                    "gender": dados.gender,
                    "race/ethnicity": dados.race_ethnicity,
                    "parental level of education": dados.parental_level_of_education,
                    "lunch": dados.lunch,
                    "test preparation course": dados.test_preparation_course,
                }
            ]
        )

        # Fazer predição
        predicao_num = modelo.predict(df_entrada)[0]

        # Obter probabilidade (se disponível)
        if hasattr(modelo.named_steps["model"], "predict_proba"):
            probabilidades = modelo.predict_proba(df_entrada)[0]
            probabilidade = float(probabilidades[int(predicao_num)])
        else:
            probabilidade = 1.0 if predicao_num > 0.5 else 0.0

        # Converter predição para texto
        predicao_texto = "Acima de 60" if predicao_num == 1 else "Abaixo de 60"

        # 💾 Salvar predição no banco de dados
        db.salvar_predicao(
            gender=dados.gender,
            race_ethnicity=dados.race_ethnicity,
            parental_level_of_education=dados.parental_level_of_education,
            lunch=dados.lunch,
            test_preparation_course=dados.test_preparation_course,
            predicao=predicao_texto,
            probabilidade=probabilidade,
        )

        return PredicaoResponse(
            predicao=predicao_texto,
            probabilidade=round(probabilidade, 4),
            dados_entrada=dados.dict(),
        )

    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Erro ao fazer predição: {str(e)}")


@app.get("/health", tags=["Health"])
def health_check():
    """Verificar saúde da API"""
    status = "healthy" if modelo is not None else "unhealthy"
    return {"status": status, "modelo_carregado": modelo is not None}


@app.get("/historico", tags=["Histórico"])
def obter_historico():
    """
    Retorna o histórico de todas as predições realizadas

    Retorna:
    - Lista de todas as predições salvas no banco de dados
    """
    predicoes = db.obter_todas_predicoes()
    return {
        "total": len(predicoes),
        "predicoes": predicoes,
    }


@app.get("/estatisticas", tags=["Histórico"])
def obter_estatisticas():
    """
    Retorna estatísticas das predições

    Retorna:
    - Total de predições
    - Contagem por resultado
    - Probabilidade média
    - Última predição realizada
    """
    return db.obter_estatisticas()


@app.post("/limpar-historico", tags=["Histórico"])
def limpar_historico():
    """
    ⚠️ Limpa todo o histórico de predições do banco de dados

    Esta ação é irreversível!
    """
    db.limpar_banco()
    return {"mensagem": "Histórico limpo com sucesso"}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")
