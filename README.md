# Stochastic Proximal Playground

Repositorio para experimentar con descenso de gradiente, métodos proximales
y sus versiones estocásticas con reducción de varianza (SPPA, SVRP, L-SVRP, SAPA),
inspirado en Traoré, Apidopoulos, Salzo, Villa (2024). This repository contains the codes for the paper: <a href="https://arxiv.org/abs/2308.09310" target="_blank">Variance reduction techniques for stochastic proximal point algorithm.</a>

## Objetivos

- Implementar:
  - Descenso de gradiente (GD) y descenso de gradiente estocástico (SGD).
  - Punto proximal (PPA) y punto proximal estocástico (SPPA).
  - Algoritmos con reducción de varianza: SVRP, L-SVRP, SAPA.
- Probarlos sobre:
  - Problema de mínimos cuadrados (regresión lineal).
  - Regresión logística.
- Comparar curvas de convergencia y coste computacional.

## Estructura

- `src/sppa/algorithms/`: implementación de los algoritmos.
- `src/sppa/problems/`: definición de problemas (f_i, gradientes, proximales).
- `experiments/`: scripts para correr experimentos reproducibles.
- `notebooks/`: exploraciones interactivas.

