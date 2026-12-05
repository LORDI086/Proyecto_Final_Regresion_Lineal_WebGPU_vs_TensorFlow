# Implementación Vectorizada de Regresión Lineal en WebGPU y Evaluación de Rendimiento frente a TensorFlow

**Tecnológico Nacional de México**

**Instituto Tecnológico de Gustavo A. Madero**

**Maestría en Inteligencia Artificial**

**Proyecto Final de Semestre**

**Primer Semestre**

**Materia:** Aprendizaje Automático

**Docente:** Dr. Jorge Ivan Rivalcoba Rivas

**Autor:** Jesús Eduardo Esquivel Marín

Por medio de la presente dejo el código y los resultados de mis pruebas comparando **WebGPU (WGSL)**, **TensorFlow.js** y **Python** para regresión lineal. Todo este código lo desarrollé y probé en **Visual Studio Code**.

## Enlaces del proyecto
- **Respaldo en GitHub:** (https://github.com/LORDI086/Proyecto_Final_Regresion_Lineal_WebGPU_vs_TensorFlow)

## Qué hay en este repositorio
- `Webgpu/`: el código en navegador, los *shaders* (`.wgsl`) y los archivos de prueba.
- `Benchmarks/`: los scripts de Python, las gráficas y los archivos `.csv` con los resultados (incluyendo `benchmark_navegador.csv`).

## Cómo probarlo rápido (ejemplo en Visual Studio Code)
1. Descarga el **ZIP** del repositorio desde GitHub y descomprímelo en una carpeta de tu computadora.
2. Abre la carpeta completa dentro de **Visual Studio Code**.
3. Abre una terminal en VS Code y levanta un servidor local con:
   ```bash
   python -m http.server 8000
   ```
   *(En algunas computadoras con Python 3 puede ser `python3 -m http.server 8000`).*
4. Deja esa terminal abierta mientras pruebas (ahí sigue corriendo el servidor local). Abre **Google Chrome** y entra a `http://localhost:8000/benchmark.html`.
5. Haz las pruebas pesadas en una pestaña limpia de Chrome para no saturar la memoria de la GPU. También puedes revisar o correrlo de la carpeta `Benchmarks/`.
