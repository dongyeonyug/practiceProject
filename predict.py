import tensorflow as tf
import numpy as np

TABLE_DATA = """시:분	강수	강수15	강수60	강수3H	강수6H	강수12H	일강수	기온	풍향1	풍속1(m/s)	풍향10	풍속10(m/s)
23:00	○	0	0	0	1.5	5.1	5.1	22.7	74.8	ENE	1.3	34.1	NE	1.7		
22:00	○	0	0	0	2.6	5.1	5.1	22.5	338.7	NNW	0.4	56.8	ENE	1.1		
21:00	○	0	0	0.7	3.6	5.1	5.1	22.3	35.6	NE	2.5	47.0	NE	2.2	
20:00	○	0	0	1.5	4.1	5.1	5.1	22.4	80.5	E	2.0	82.2	E	2.0	
19:00	○	0.3	0.7	2.6	5.1	5.1	5.1	22.4	82.5	E	2.2	77.6	ENE	1.3	
18:00	○	0.2	0.8	2.9	4.4	4.4	4.4	22.9	131.0	SE	1.1	104.2	ESE	1.4	
17:00	○	0.1	1.1	2.6	3.6	3.6	3.6	23.5	188.4	S	1.4	174.3	S	1.6	
16:00	●	0.3	1.0	2.5	2.5	2.5	2.5	23.6	230.1	SW	2.8	220.7	SW	1.9	
15:00	●	0.2	0.5	1.5	1.5	1.5	1.5	23.8	278.1	W	1.8	204.6	SSW	2.4	
14:00	●	0.1	1.0	1.0	1.0	1.0	1.0	24.0	184.0	S	4.4	179.3	S	3.0	
13:00	○	0	0	0	0	0	0	27.8	213.4	SSW	3.9	213.4	SSW	4.4	
12:00	○	0	0	0	0	0	0	28.6	197.2	SSW	3.2	185.2	S	3.4	
11:00	○	0	0	0	0	0	0	29.1	191.8	SSW	4.0	186.8	S	3.4	
10:00	○	0	0	0	0	0	0	27.6	199.5	SSW	3.2	180.7	S	2.8	
09:00	○	0	0	0	0	0	0	27.1	165.3	SSE	3.2	165.3	SSE	2.8	
08:00	○	0	0	0	0	0	0	26.9	93.5	E	0.9	86.9	E	0.4	
07:00	○	0	0	0	0	0	0	25.9	73.2	ENE	0.6	82.7	E	0.8	
06:00	○	0	0	0	0	0	0	25.7	93.2	E	0.8	26.5	NNE	0.3	
05:00	○	0	0	0	0	0	0	25.8	173.6	S	1.7	199.7	SSW	1.8	
04:00	○	0	0	0	0	0	0	25.9	283.2	WNW	1.7	301.0	WNW	1.2	
03:00	○	0	0	0	0	0	0	25.9	183.9	S	1.1	186.8	S	1.2	
02:00	○	0	0	0	0	0	0	25.9	183.6	S	1.3	181.0	S	1.1	
01:00	○	0	0	0	0	0	0	25.9	177.1	S	1.3	197.1	SSW	0.8	
00:00	○	0	0	0	0	0	0	26.0	200.5	SSW	1.9	187.2	S	1.6	"""
MODEL_PATH = './data/model.h5'


def extract_temperature_from_table():
    data = TABLE_DATA.split('\n')
    data = data[1:]
    data = [float(x.split('\t')[8]) for x in data[::-1]]
    return np.asarray(data)


def forecast(temperature):
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    predict = model.predict(temperature[np.newaxis])[0][0]
    if predict > 30:
        print("날씨가 많이 더울 예정입니다. 야외활동에 주의하세요")
    elif predict > 25:
        print("날씨가 더울 예정입니다. 옷을 가볍게 입고 나가세요")
    elif predict > 15:
        print("야외활동 하기 좋은 날씨입니다. 책상을 벗어나는 하루를 만들어 보는건 어떨까요")
    elif predict > 5:
        print("선선한 날씨입니다. 가벼운 외투 하나더 챙겨 입는것을 추천드립니다")
    elif predict > -5:
        print("날씨가 추울 예정입니다. 옷을 두껍게 입고 나가세요")
    elif predict > -15:
        print("날씨가 많이 추울 예정입니다. 야외활동에 주의하세요")


if __name__ == '__main__':
    temperature = extract_temperature_from_table()
    forecast(temperature)

