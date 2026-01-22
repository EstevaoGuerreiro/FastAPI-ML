#!/usr/bin/env python3
"""
🎓 Predição de Desempenho Escolar - FastAPI
Inicie esta API para começar a fazer predições!
"""

import subprocess
import sys
import time
import webbrowser
from pathlib import Path


def banner():
    """Exibe banner inicial"""
    print(
        """
    ╔══════════════════════════════════════════════════════════════════╗
    ║                                                                  ║
    ║  🎓 API DE PREDIÇÃO DE DESEMPENHO ESCOLAR                       ║
    ║                                                                  ║
    ║  Desenvolvido com FastAPI                                       ║
    ║  Modelo: LogisticRegression (96.55% acurácia)                   ║
    ║                                                                  ║
    ║  Rota Principal: POST /predict                                  ║
    ║  Documentação: http://localhost:8000/docs                       ║
    ║                                                                  ║
    ╚══════════════════════════════════════════════════════════════════╝
    """
    )


def check_dependencies():
    """Verifica se todas as dependências estão instaladas"""
    print("\n📦 Verificando dependências...")

    required_packages = [
        "fastapi",
        "uvicorn",
        "pydantic",
        "joblib",
        "sklearn",
        "pandas",
    ]
    missing = []

    for package in required_packages:
        try:
            __import__(package)
            print(f"  ✅ {package}")
        except ImportError:
            print(f"  ❌ {package} - FALTANDO")
            missing.append(package)

    if missing:
        print(f"\n❌ Pacotes faltando: {', '.join(missing)}")
        print(f"Execute: pip install {' '.join(missing)}")
        return False

    print("\n✅ Todas as dependências estão instaladas!")
    return True


def check_model():
    """Verifica se o modelo está presente"""
    print("\n🤖 Verificando modelo...")

    # Alinhar com api.py, que carrega 'pipeline_logistic.joblib'
    model_path = Path(__file__).parent / "pipelines_salvos" / "pipeline_logistic.joblib"

    if model_path.exists():
        print(f"  ✅ Modelo encontrado: {model_path}")
        return True
    else:
        print(f"  ❌ Modelo não encontrado: {model_path}")
        print(f"  Execute o notebook 'modelo.ipynb' e garanta que o arquivo seja salvo nesse caminho.")
        return False


def main():
    """Função principal"""
    banner()

    # Verificar dependências
    if not check_dependencies():
        print("\n❌ Por favor, instale as dependências e tente novamente")
        sys.exit(1)

    # Verificar modelo
    if not check_model():
        print(
            "\n❌ Por favor, treine o modelo primeiro ou coloque o arquivo correto na pasta"
        )
        sys.exit(1)

    # Tudo pronto!
    print("\n" + "=" * 70)
    print("✨ TUDO PRONTO PARA INICIAR A API!")
    print("=" * 70)

    print(
        """
    📖 Documentação e Testes:
    
    1. Acesse a documentação interativa:
       👉 http://localhost:8000/docs
    
    2. Ou use curl para fazer uma requisição:
       curl -X POST "http://localhost:8000/predict" \\
         -H "Content-Type: application/json" \\
         -d '{
           "gender": "female",
           "race_ethnicity": "group B",
           "parental_level_of_education": "bachelor'"'"'s degree",
           "lunch": "standard",
           "test_preparation_course": "completed"
         }'
    
    3. Ou teste com Python:
       python test_api_simples.py (em outro terminal)
    
    ═════════════════════════════════════════════════════════════════════
    
    Iniciando a API...
    """
    )

    try:
        # Tentar abrir a documentação no navegador após 2 segundos
        import threading

        def open_browser():
            time.sleep(2)
            try:
                webbrowser.open("http://localhost:8000/docs")
                print("\n✅ Documentação aberta no navegador!")
            except:
                pass

        thread = threading.Thread(target=open_browser, daemon=True)
        thread.start()

        # Iniciar a API
        print("\n🚀 Iniciando uvicorn...\n")
        subprocess.run(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "api:app",
                "--reload",
                "--host",
                "0.0.0.0",
                "--port",
                "8000",
                "--log-level",
                "info",
            ]
        )

    except KeyboardInterrupt:
        print("\n\n⛔ API interrompida pelo usuário")
        sys.exit(0)
    except Exception as e:
        print(f"\n❌ Erro ao iniciar a API: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
