# Two View Epipolar Geometry


Você observou exatamente o que aconteceu: o resultado do SIFT está geometricamente correto — as retas convergem de forma coerente com o movimento lateral da câmera e os pontos estão bem distribuídos pelos dois livros. Já no ORB, a matriz fundamental sofreu uma degeneração clássica, fazendo o epipolo cair bem no meio da capa do livro azul.   

Três fatores explicam essa diferença drástica:

* Degeneração por pontos coplanares e aglomerados (causa principal): Olhando os pontos no resultado do ORB, quase todos os inliers ficaram concentrados em uma área minúscula sobre um único plano (o texto Basic Electronics da capa azul). Na geometria epipolar, quando os pontos usados para estimar $F$ pertencem a um mesmo plano, o sistema fica subdeterminado: qualquer matriz da forma $F = [e']_\times H$ (onde $H$ é a homografia do plano e $e'$ é um epipolo arbitrário) zera o erro epipolar. O RANSAC acabou "travando" nessa solução degenerada, gerando o efeito de estrela no meio do livro.   

* Limitação do ORB sob mudança de perspectiva: O ORB (baseado em FAST + descritor binário BRIEF) é muito menos invariante a mudanças de escala e distorção de perspectiva do que o SIFT. Além disso, o padrão nfeatures=500 tende a acumular quase todos os keypoints onde há maior contraste local (letras brancas no fundo azul), deixando o resto da cena sem cobertura.

Essa comparação entre os dois resultados dá um excelente exemplo prático para o seu relatório sobre por que a distribuição espacial e a não-coplanaridade dos pontos são críticas na estimação da matriz fundamental.