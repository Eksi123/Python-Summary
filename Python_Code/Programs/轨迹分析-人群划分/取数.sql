-- 数据埋点
select vin,
get_json_object(`datacontent`,'$[0].collectTime') as collectTime,
get_json_object(`datacontent`,'$[0]._S0000[1]') as GPS_DirectionAngle,
get_json_object(`datacontent`,'$[0]._S0000[2]') as GPSTime,
get_json_object(`datacontent`,'$[0]._S0000[4]') as GPS_LatitudeStatus,
get_json_object(`datacontent`,'$[0]._S0000[7]') as GPS_Longitude,
get_json_object(`datacontent`,'$[0]._S0217[7]') as SOFV_StopEnable
from iov_faw_data.hs6_status
where days in ('2023-04-25','2023-04-26','2023-04-27') 
and vin='LFPH4CPP5P1B00372'