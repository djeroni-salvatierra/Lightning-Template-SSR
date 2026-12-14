# Esbòs de funcionament d'`SSRNet`

Esquema visual i intuïtiu de com [`SSRNet`](../src/models/ssrnet.py) transforma una imatge **RGB (3 canals)** en un **cub multiespectral de 31 bandes (`400–700 nm`)**.

*(Obre aquest fitxer i prem **`Ctrl+Shift+V`** per veure els diagrames Mermaid renderitzats.)*

---

## 1. Arquitectura global (`SSRNet`)

```mermaid
flowchart TD
    IN["Entrada low: (B, 3, H/r, W/r)"] --> UP{"sampling > 1?"}
    UP -- "Sí (LSSR x2/x4)" --> BIC["Interpolació bicúbica -> (B, 3, H, W)"]
    UP -- "No (SSR x1)" --> X["x: (B, 3, H, W)"]
    BIC --> X

    X --> SKIP["spectral_skip: Conv1x1 (3 -> 31) - 124 pesos"]

    X --> INP["in_proj: Conv3x3 (3 -> 96) - 2.688 pesos"]
    INP --> BODY["body: 8 x SpectralResBlock (96 -> 96) - 1.347.936 pesos"]
    BODY --> OUTP["out_proj: Conv3x3 (96 -> 31) - 26.815 pesos"]

    SKIP --> ADD["Suma residual: skip + res"]
    OUTP --> ADD
    ADD --> PRED["Sortida pred: (B, 31, H, W) - Total: 1.377.563 pesos"]
```

---

## 2. Zoom dins d'un `SpectralResBlock` (n'hi ha 8 en cadena)

```mermaid
flowchart LR
    X["x (B, 96, H, W)"] --> C1["conv1: Conv3x3 (96 -> 96)"]
    C1 --> ACT["GELU"]
    ACT --> C2["conv2: Conv3x3 (96 -> 96)"]
    C2 --> CA["ChannelAttention (Squeeze-and-Excitation)"]
    CA --> SUM["x + res (sense ReLU final)"]
    X --> SUM
    SUM --> OUT["Sortida bloc (B, 96, H, W)"]
```

- **Per què `GELU` i no `ReLU` final?** Sense `BatchNorm`, deixar `x + res` sense `ReLU` evita el *Dying ReLU* i permet que cada bloc pugui **sumar o restar** correccions lliurement.

---

## 3. Zoom dins de `ChannelAttention`

```mermaid
flowchart LR
    R["res (B, 96, H, W)"] --> POOL["AdaptiveAvgPool2d(1) -> (B, 96, 1, 1)"]
    POOL --> FC1["Conv1x1 (96 -> 12)"]
    FC1 --> G["GELU"]
    G --> FC2["Conv1x1 (12 -> 96)"]
    FC2 --> SIG["Sigmoid -> pesos en (0, 1)"]
    SIG --> MUL["res * pesos (canal a canal)"]
    R --> MUL
    MUL --> OUT["res ponderat (B, 96, H, W)"]
```

- Resumeix cada canal en la seva mitjana global, passa pel coll d'ampolla `hidden = 96 // 8 = 12` per capturar relacions entre canals, i amb `Sigmoid` decideix quant deixa passar de cada canal (de `0` a `1`).

---

## 4. Versió ràpida en text (ASCII)

```text
Entrada RGB: (B, 3, H/r, W/r)
      │
      ▼  [si sampling > 1: bicúbica -> (B, 3, H, W)]
      │
      ├──────────────────────────────────────────┐
      │                                          │
      ▼  Branca curta (lineal)                   ▼  Branca profunda (no lineal + espacial)
  spectral_skip: Conv 1x1 (3 -> 31)          in_proj: Conv 3x3 (3 -> 96)
  (matriu inversa lineal 31x3)                   │
      │                                          ▼
      │                                      8 x SpectralResBlock (96 canals):
      │                                        [Conv3x3 -> GELU -> Conv3x3 -> CA] + x
      │                                          │
      │                                          ▼
      │                                      out_proj: Conv 3x3 (96 -> 31)
      │                                          │
      └───────────────────► ( + ) ◄──────────────┘
                              │
                              ▼
                  Sortida: (B, 31, H, W)
                   (400 nm ... 700 nm)
```

---

## 5. Resum intuïtiu en 4 idees

| Etapa | Forma del tensor | Què fa intuïtivament | Pesos |
| :--- | :--- | :--- | ---: |
| `bicubic` *(només si `sampling > 1`)* | `(B, 3, H, W)` | Puja la resolució espacial abans de reconstruir bandes. | `0` |
| `spectral_skip` (`Conv1×1`) | `(B, 31, H, W)` | Fa una **primera aproximació lineal** `3 → 31` píxel a píxel. | `124` |
| `in_proj` + `8 × SpectralResBlock` | `(B, 96, H, W)` | Mira el veïnat (`37×37` px) i pondera canals (`CA`) per aprendre el **residu no lineal** que falta. | `1.350.624` |
| `out_proj` + suma `skip + res` | `(B, 31, H, W)` | Tradueix les correccions a 31 bandes i les suma a la base lineal. | `26.815` |
| **Total** | **`(B, 31, H, W)`** | **Cub multiespectral complet (`400–700 nm`)** | **`1.377.563`** |
