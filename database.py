"""
Módulo de gerenciamento do banco de dados SQLite
Salva todas as predições realizadas pela API
"""

import sqlite3
from pathlib import Path
from datetime import datetime
from typing import List, Dict
import json


class DatabaseManager:
    """Gerenciador do banco de dados SQLite para predições"""

    def __init__(self, db_path: str = "predicoes.db"):
        """
        Inicializa o gerenciador do banco de dados

        Args:
            db_path: Caminho do arquivo SQLite
        """
        self.db_path = Path(db_path)
        self.inicializar_banco()

    def inicializar_banco(self):
        """Cria a tabela de predições se não existir"""
        try:
            conexao = sqlite3.connect(self.db_path)
            cursor = conexao.cursor()

            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS predicoes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    data_hora TEXT NOT NULL,
                    gender TEXT NOT NULL,
                    race_ethnicity TEXT NOT NULL,
                    parental_level_of_education TEXT NOT NULL,
                    lunch TEXT NOT NULL,
                    test_preparation_course TEXT NOT NULL,
                    predicao TEXT NOT NULL,
                    probabilidade REAL NOT NULL,
                    criado_em TEXT DEFAULT CURRENT_TIMESTAMP
                )
                """
            )

            # Criar índice para melhorar buscas por data
            cursor.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_data_hora 
                ON predicoes(data_hora)
                """
            )

            conexao.commit()
            conexao.close()
            print(f"✅ Banco de dados inicializado em: {self.db_path}")
        except sqlite3.Error as e:
            print(f"❌ Erro ao inicializar banco de dados: {e}")

    def salvar_predicao(
        self,
        gender: str,
        race_ethnicity: str,
        parental_level_of_education: str,
        lunch: str,
        test_preparation_course: str,
        predicao: str,
        probabilidade: float,
    ) -> bool:
        """
        Salva uma predição no banco de dados

        Args:
            gender: Gênero do aluno
            race_ethnicity: Etnia/grupo racial
            parental_level_of_education: Nível educacional dos pais
            lunch: Tipo de almoço
            test_preparation_course: Curso de preparação para teste
            predicao: Resultado da predição
            probabilidade: Confiança da predição

        Returns:
            True se salvo com sucesso, False caso contrário
        """
        try:
            conexao = sqlite3.connect(self.db_path)
            cursor = conexao.cursor()

            data_hora = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

            cursor.execute(
                """
                INSERT INTO predicoes 
                (data_hora, gender, race_ethnicity, parental_level_of_education, 
                 lunch, test_preparation_course, predicao, probabilidade)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    data_hora,
                    gender,
                    race_ethnicity,
                    parental_level_of_education,
                    lunch,
                    test_preparation_course,
                    predicao,
                    probabilidade,
                ),
            )

            conexao.commit()
            conexao.close()
            print(f"✅ Predição salva com sucesso: {predicao} ({probabilidade})")
            return True

        except sqlite3.Error as e:
            print(f"❌ Erro ao salvar predição: {e}")
            return False

    def obter_todas_predicoes(self) -> List[Dict]:
        """
        Obtém todas as predições do banco de dados

        Returns:
            Lista de dicionários com as predições
        """
        try:
            conexao = sqlite3.connect(self.db_path)
            conexao.row_factory = sqlite3.Row  # Retornar como dicionário
            cursor = conexao.cursor()

            cursor.execute("SELECT * FROM predicoes ORDER BY data_hora DESC")
            predicoes = [dict(row) for row in cursor.fetchall()]

            conexao.close()
            return predicoes

        except sqlite3.Error as e:
            print(f"❌ Erro ao buscar predições: {e}")
            return []

    def obter_estatisticas(self) -> Dict:
        """
        Obtém estatísticas das predições

        Returns:
            Dicionário com estatísticas
        """
        try:
            conexao = sqlite3.connect(self.db_path)
            cursor = conexao.cursor()

            # Total de predições
            cursor.execute("SELECT COUNT(*) as total FROM predicoes")
            total = cursor.fetchone()[0]

            # Contagem por resultado
            cursor.execute(
                """
                SELECT predicao, COUNT(*) as count 
                FROM predicoes 
                GROUP BY predicao
                """
            )
            por_resultado = {row[0]: row[1] for row in cursor.fetchall()}

            # Probabilidade média
            cursor.execute("SELECT AVG(probabilidade) as media FROM predicoes")
            prob_media = cursor.fetchone()[0] or 0

            # Última predição
            cursor.execute(
                """
                SELECT data_hora, predicao, probabilidade 
                FROM predicoes 
                ORDER BY data_hora DESC 
                LIMIT 1
                """
            )
            ultima = cursor.fetchone()

            conexao.close()

            return {
                "total_predicoes": total,
                "por_resultado": por_resultado,
                "probabilidade_media": round(prob_media, 4),
                "ultima_predicao": (
                    {
                        "data_hora": ultima[0],
                        "resultado": ultima[1],
                        "probabilidade": ultima[2],
                    }
                    if ultima
                    else None
                ),
            }

        except sqlite3.Error as e:
            print(f"❌ Erro ao buscar estatísticas: {e}")
            return {}

    def limpar_banco(self):
        """Limpa todas as predições do banco de dados"""
        try:
            conexao = sqlite3.connect(self.db_path)
            cursor = conexao.cursor()

            cursor.execute("DELETE FROM predicoes")
            conexao.commit()
            conexao.close()
            print("✅ Banco de dados limpo")
            return True

        except sqlite3.Error as e:
            print(f"❌ Erro ao limpar banco: {e}")
            return False


# Instância global do gerenciador
db = DatabaseManager()
