# 577-link and KNN 3-5 graphs (same construction as in an earlier analysis). Reads the map only; no fitting and no outcome variable.
suppressPackageStartupMessages({library(sf);library(spdep);library(INLA)})
W<-file.path(Sys.getenv("DMT_ROOT"),"입력");S<-Sys.getenv("SHAPEFILE")
G<-st_read(S,quiet=TRUE);nf<-function(x)stringi::stri_trans_nfc(enc2utf8(x));M<-read.csv(file.path(W,"area_map_229.csv"),fileEncoding="UTF-8-BOM",check.names=FALSE);M<-M[order(M$area),]
stopifnot(nrow(G)==229L,identical(nf(G$region),nf(M$map_region)));cat("지도 순서 = area_map: TRUE\n")
cen<-suppressWarnings(st_coordinates(st_centroid(st_geometry(G))))
nb<-suppressWarnings(poly2nb(G,queen=TRUE));isl<-which(card(nb)==0);if(length(isl)){kn<-knearneigh(cen,k=1)$nn;for(i in isl){j<-kn[i,1];nb[[i]]<-sort(unique(c(nb[[i]][nb[[i]]>0],j)));nb[[j]]<-sort(unique(c(nb[[j]][nb[[j]]>0],i)))}}
L<-list(g577=nb);for(k in 3:5)L[[paste0("knn",k)]]<-make.sym.nb(knn2nb(knearneigh(cen,k=k)))
for(k in names(L)){f<-file.path(W,paste0("graph_",k,".graph"));stopifnot(!file.exists(f));nb2INLA(f,L[[k]]);g<-inla.read.graph(f);cat(k,"간선",sum(g$nnbs)/2,"이웃 없음",sum(g$nnbs==0),"성분",n.comp.nb(L[[k]])$nc,"\n")}
g<-inla.read.graph(file.path(W,"graph_593.graph"));cat("593 간선",sum(g$nnbs)/2,"| 577의 간선 수 확인",sum(card(L$g577))/2==577,"\n");stopifnot(sum(g$nnbs)/2==593,sum(card(L$g577))/2==577)
