#pragma once

#include <vector>
//#include <cv.h>  

#ifdef __cplusplus
extern "C" {
#endif

	using namespace std;
	using namespace cv;

	enum IMAGETYPE {
		XIAOMISFR_raw = 0,
		XIAOMISFR_RGB = 1
	};

	struct POLAR_COORDINATE {
		double field;
		double angle;
	};

	struct SFRVALUE {
		double freqDivide; //分频
		double HValue; //SFR H值
					   // 临时版本
		vector<double> LHValue;
		vector<double> RHValue;

		double VValue; //SFR V值
					   // 临时版本
		vector<double> UVValue;
		vector<double> DVValue;
	};

	struct ROIUDLR {
		vector<CvRect> LHRoi;
		vector<CvRect> RHRoi;
		vector<CvRect> UVRoi;
		vector<CvRect> DVRoi;
	};
	struct SFR_RESULT_LIST {
		int errH;                   //H值错误的原因
		int errV;                   //V值错误的原因
		POLAR_COORDINATE spot_Polar;  //测试点的极坐标
		vector<SFRVALUE> SFRValue;  //SFR测试值
		CvPoint spot_Rect;         //测试点对应的直角坐标
		vector<CvRect> ROIs;        //测试点计算SFR值选取的ROI
		vector<ROIUDLR> roivecRects;
	};

	struct INPUTIMG_INFO {
		unsigned char* rgbData;
		unsigned char* rawData;
		IMAGETYPE imgType;
		char* pattern;
		int width;
		int height;
		bool logSave;
	};
	struct INPUTEVIR_INFO {
		float iObjectdis;//物距
		float Gridsize;//格子尺寸
		float fMagnif;//增距镜放大倍率
		float fpixelsize;//pixel大小
	};

	struct FREQ_LIMIT_RESULT {
		POLAR_COORDINATE spot_Polar;
		double freq_limit_H;
		double freq_limit_V;
	};

	__declspec(dllexport) int SFRDemoFunc_mode3(int iMode, vector<SFR_RESULT_LIST> &SFRTestResult, INPUTEVIR_INFO inEnvironmentInfo, double sfr_limit, vector<FREQ_LIMIT_RESULT> &freq_limit_result,
		INPUTIMG_INFO inImageInfo, vector<float> spatialFeq, float * fFovValue, float  * fEFL, float * fBv, float* gridH, float* gridW, int gridLen = 120, char* output = NULL, char* tag = NULL, float incline = 8.0);

#ifdef __cplusplus
}
#endif