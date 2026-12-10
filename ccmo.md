População1 <- InicializaçãoComSementeNoA*
População2 <- InicializaçãoComSementeNoA* com maior nível de ruído
Avaliar a População 1 pelo mapa atual
Avaliar a População 2 pelo mapa original

Enquanto iteracoes < 2000:
    Parent1 <- N/2 parentes decididos por torneios binários na população 1
    Parent2 <- N/2 parentes decididos por torneios binários na população 2
    Off1 <- Gerado por meio dos parentes 1 (Cruzamento por pontos coincidentes e Mutação por Ruído)
    Off2 <- idem

    Populacao1 <- populacao1 U off1 U off2
    Populacao2 <- populacao2 U off1 U off2

    Avaliar a Populacao 1 com base no mapa com novos obstáculos
    Avaliar a Populacao 2 com base no mapa dos obstaculos iniciais

    Populacao1 <- Selecionar N soluções da populacao1
    Populacao2 <- Selecionar N soluções da populacao2

Retorna a Populacao1