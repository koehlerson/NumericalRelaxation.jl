# Multi-Dimensional Rank-one Convexification

## API

```@docs
NumericalRelaxation.R1Convexification
NumericalRelaxation.GradientGrid
NumericalRelaxation.ParametrizedR1Directions
NumericalRelaxation.ℛ¹Direction
NumericalRelaxation.ℛ¹DirectionBuffered
NumericalRelaxation.GradientGridBuffered
NumericalRelaxation.convexify!
NumericalRelaxation.HROC
NumericalRelaxation.convexify(hroc::HROC,buffer::HROCBuffer,W::FUN,F::T1,xargs::Vararg{Any,XN}) where {T1,FUN,XN}
NumericalRelaxation.convexify(prev_F,prev_bt::BinaryLaminationTree,hroc::HROC,buffer::HROCBuffer,constraint,irr,W::FUN,F::T1,xargs::Vararg{Any,XN}) where {T1,FUN,XN}
NumericalRelaxation.FlatK
NumericalRelaxation.SharedLinePlanes
NumericalRelaxation.FlatKBuffer
NumericalRelaxation.FlatSearch
NumericalRelaxation.FlatSearchBuffer
NumericalRelaxation.BranchSearch
NumericalRelaxation.BranchSearchBuffer
NumericalRelaxation.LaminateBFGS
NumericalRelaxation.EllipticRelaxation
NumericalRelaxation.EllipticRelaxationBuffer
NumericalRelaxation.relax
NumericalRelaxation.acoustic_minimum
NumericalRelaxation.convexify(bs::NumericalRelaxation.BranchSearch,buffer::NumericalRelaxation.BranchSearchBuffer,W::FUN,F::Tensor{2,3,T,N},xargs::Vararg{Any,XN}) where {FUN,T,N,XN}
NumericalRelaxation.SharedLinePlanesBuffer
NumericalRelaxation.SVDCartesianPlanes
NumericalRelaxation.DirectionPoolPlanes
NumericalRelaxation.CataloguePlanes
NumericalRelaxation.FixedFlats
NumericalRelaxation.candidate_flats!
NumericalRelaxation.relax_flats!
NumericalRelaxation.laminates
NumericalRelaxation.microstructure_catalogue
NumericalRelaxation.twin_solutions
NumericalRelaxation.convexify(fk::NumericalRelaxation.FlatK,buffer::NumericalRelaxation.FlatKBuffer,W::FUN,F::Tensor{2},xargs::Vararg{Any,XN}) where {FUN,XN}
```
