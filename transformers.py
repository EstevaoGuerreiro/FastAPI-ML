"""
Transformadores customizados para preprocessamento de dados
"""

import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import LabelEncoder


class LabelEncoderTransformer(BaseEstimator, TransformerMixin):
    """Transformador que aplica LabelEncoder em colunas categóricas"""

    def __init__(self, categorical_cols=None, numeric_cols=None):
        self.categorical_cols = categorical_cols or []
        self.numeric_cols = numeric_cols or []
        self.label_encoders = {}
        self.feature_names_out_ = None
        self.all_columns = None

    def fit(self, X, y=None):
        """Treina os encoders"""
        # Se receber array, converte para DataFrame
        if isinstance(X, np.ndarray):
            self.all_columns = self.categorical_cols + self.numeric_cols
            X = pd.DataFrame(X, columns=self.all_columns)
        else:
            self.all_columns = list(X.columns)

        X_copy = X.copy()

        # Treinar encoders apenas para colunas categóricas
        for col in self.categorical_cols:
            if col in X_copy.columns:
                le = LabelEncoder()
                le.fit(X_copy[col].astype(str))
                self.label_encoders[col] = le

        # Salvar ordem das features
        self.feature_names_out_ = self.all_columns
        return self

    def transform(self, X):
        """Transforma os dados"""
        # Se receber array, converte para DataFrame
        if isinstance(X, np.ndarray):
            X = pd.DataFrame(X, columns=self.all_columns)

        X_copy = X.copy()

        # Codificar apenas as colunas categóricas
        for col in self.categorical_cols:
            if col in X_copy.columns:
                X_copy[col] = self.label_encoders[col].transform(
                    X_copy[col].astype(str)
                )

        # Retornar array
        return X_copy[self.feature_names_out_].values

    def get_feature_names_out(self, input_features=None):
        """Retorna nomes das features após transformação"""
        return np.array(self.feature_names_out_)


class SmartLabelEncoderTransformer(BaseEstimator, TransformerMixin):
    """Codifica colunas categóricas APENAS se forem strings (raw data)"""

    def __init__(self, label_encoders=None, categorical_cols=None, numeric_cols=None):
        self.label_encoders = label_encoders or {}
        self.categorical_cols = categorical_cols or []
        self.numeric_cols = numeric_cols or []
        self.all_columns = (
            categorical_cols + numeric_cols
            if categorical_cols and numeric_cols
            else None
        )

    def fit(self, X, y=None):
        """Não precisa treinar"""
        if isinstance(X, np.ndarray) and self.all_columns is None:
            self.all_columns = self.categorical_cols + self.numeric_cols
        return self

    def transform(self, X):
        """Codifica APENAS se X for DataFrame com colunas string"""
        # Se for array numérico, retorna como está (já foi codificado)
        if isinstance(X, np.ndarray):
            return X

        # Se for DataFrame, aplica a codificação
        X_copy = X.copy()
        for col in self.categorical_cols:
            if col in X_copy.columns and X_copy[col].dtype == "object":
                # Só codifica se for string
                X_copy[col] = self.label_encoders[col].transform(
                    X_copy[col].astype(str)
                )

        return X_copy[self.all_columns].values
