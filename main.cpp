#include <opencv2/opencv.hpp>
#include <iostream>


inline uchar toGrey(const cv::Vec3b& pixel) {
	return static_cast<uchar>(0.3 * pixel[2] + 0.6 * pixel[1] + 0.1 * pixel[0]);
}

inline cv::Vec3b translation(const cv::Mat& src, int y, int x, int dy, int dx, const cv::Vec3b& border = cv::Vec3b(0, 0, 0)) {
	int sy = y - dy;
	int sx = x - dx;
	if(sy < 0 || sy >= src.rows || sx < 0 || sx >= src.cols) return border;
	return src.at<cv::Vec3b>(sy, sx);
}

inline cv::Vec3b scaling(const cv::Mat & src, int y, int x, double s, const cv::Vec3b& border = cv::Vec3b(0, 0, 0)) {
	double syf = static_cast<double>(y) / s;
	double sxf = static_cast<double>(x) / s;
	int sy = static_cast<int>(std::floor(syf + 0.5)); 
	int sx = static_cast<int>(std::floor(sxf + 0.5));
	if (sy < 0 || sy >= src.rows || sx < 0 || sx >= src.cols) return border;
	return src.at<cv::Vec3b>(sy, sx);

}

inline cv::Vec3b rotation_center(const cv::Mat& src, int y, int x, double angle_deg,
	const cv::Vec3b& border = cv::Vec3b(0, 0, 0)) {
	const double t = angle_deg * CV_PI / 180.0;
	const double c = std::cos(t), s = std::sin(t);
	const double cx = (src.cols - 1) * 0.5;
	const double cy = (src.rows - 1) * 0.5;

	const double xd = x - cx, yd = y - cy;
	const double xs = c * xd + s * yd + cx;
	const double ys = -s * xd + c * yd + cy;

	const int sx = static_cast<int>(std::lround(xs));
	const int sy = static_cast<int>(std::lround(ys));
	if (sy < 0 || sy >= src.rows || sx < 0 || sx >= src.cols) return border;
	return src.at<cv::Vec3b>(sy, sx);
}


inline cv::Vec3b rotation_center_via_matrix(const cv::Mat& src, const cv::Matx33d& Hinv,  int y, int x,  const cv::Vec3b& border = cv::Vec3b(0, 0, 0)) {
	cv::Matx31d p(x, y, 1.0);        // column vector [x, y, 1]^T
	cv::Matx31d src_p = Hinv * p;    // Hinv = H.inv()
	double xs = src_p(0);
	double ys = src_p(1);

	const int sx = static_cast<int>(std::lround(xs));
	const int sy = static_cast<int>(std::lround(ys));
	if (sy < 0 || sy >= src.rows || sx < 0 || sx >= src.cols) return border;
	return src.at<cv::Vec3b>(sy, sx);


}

inline cv::Matx33d rotationMatrixInverse(const cv::Mat& src ,double angle_deg) {
	const double t = angle_deg * CV_PI / 180.0;
	const double c = std::cos(t), s = std::sin(t);
	const double cx = (src.cols - 1) * 0.5;
	const double cy = (src.rows - 1) * 0.5;


	//This is the rotation R(theta)
	cv::Matx33d R(c, -s, 0,
		s, c, 0,
		0, 0, 1);

	cv::Matx33d T(1, 0, -cx,
		0, 1, -cy,
		0, 0, 1);

	cv::Matx33d T_back(1, 0, cx,
		0, 1, cy,
		0, 0, 1);


	cv::Matx33d H = T_back * R * T;

	cv::Matx33d Hinv = H.inv();

	return Hinv;
}

//inline cv::Matx33d rotationMatrixForward(const cv::Mat& src, double angle_deg) {
//	const double t = angle_deg * CV_PI / 180.0;
//	const double c = std::cos(t), s = std::sin(t);
//	const double cx = (src.cols - 1) * 0.5;
//	const double cy = (src.rows - 1) * 0.5;
//
//
//	//This is the rotation R(theta)
//	cv::Matx33d R(c, -s, 0,
//		s, c, 0,
//		0, 0, 1);
//
//	cv::Matx33d T(1, 0, -cx,
//		0, 1, -cy,
//		0, 0, 1);
//
//	cv::Matx33d T_back(1, 0, cx,
//		0, 1, cy,
//		0, 0, 1);
//
//
//	cv::Matx33d H = T_back * R * T;
//
//
//	return H;
//}

inline cv::Matx33d rotationMatrixForward(const cv::Mat& src, double angle_deg, int& outWidth, int& outHeight) {
	const double t = angle_deg * CV_PI / 180.0;
	const double c = std::cos(t), s = std::sin(t);
	const double cx = (src.cols - 1) * 0.5;
	const double cy = (src.rows - 1) * 0.5;

	// Rotation around center
	cv::Matx33d R(c, -s, 0,
		s, c, 0,
		0, 0, 1);

	cv::Matx33d T(1, 0, -cx,
		0, 1, -cy,
		0, 0, 1);

	cv::Matx33d T_back(1, 0, cx,
		0, 1, cy,
		0, 0, 1);

	cv::Matx33d H = T_back * R * T;

	// Apply to corners
	std::vector<cv::Point2f> corners = {
	{0,0},
	{static_cast<float>(src.cols - 1), 0},
	{0, static_cast<float>(src.rows - 1)},
	{static_cast<float>(src.cols - 1), static_cast<float>(src.rows - 1)}
	};

	double min_x = 1e9, min_y = 1e9;
	double max_x = -1e9, max_y = -1e9;
	for (auto& pt : corners) {
		cv::Matx31d p(pt.x, pt.y, 1.0);
		cv::Matx31d p_rot = H * p;
		min_x = std::min(min_x, p_rot(0));
		min_y = std::min(min_y, p_rot(1));
		max_x = std::max(max_x, p_rot(0));
		max_y = std::max(max_y, p_rot(1));
		
	}

	// Translation to shift into positive quadrant
	cv::Matx33d T_shift(1, 0, -min_x,
		0, 1, -min_y,
		0, 0, 1);


	outWidth = static_cast<int>(std::ceil(max_x - min_x));
	outHeight = static_cast<int>(std::ceil(max_y - min_y));

	return T_shift * H;
}






int main() {
	///////////////////////////////////////////////////////


	/* 1. Read, Display, and Saave an Image  */

	//const std::string in_patch = "E:\\Programare in timp liber\\Learning\\BUB\\task.PNG";
	//const std::string out_path = "E:\\Programare in timp liber\\Learning\\BUB\\taskCopy.PNG";
	//cv::Mat img = cv::imread(in_path, cv::IMREAD_COLOR);
	//cv::imshow("Demo", img);
	//cv::waitKey(0);

	///*cv::imwrite(out_path, img);  */
	//std::cout << "Saved a copy to: " << out_path << std::endl;
	//

	//return 0; 



	///////////////////////////////////////////////////////


	/* 2. Draw Shapes */



	/*const int height = 800, width = 800;*/
	/*cv::Mat img = */


	/*cv::Point p1(width/2, height/2 );
	



	cv::Mat img(height, width, CV_8UC3, cv::Scalar(0, 255, 0));
	circle(img, p1, 200, cv::Scalar(255, 0, 0), cv::FILLED);
	circle(img, p1, 100, cv::Scalar(255, 255, 255), 10, cv::LINE_AA);

	cv::imshow("Demo", img);
	cv::waitKey(0);

	return 0;*/


	///////////////////////////////////////////////////////




	/* 3.  Greyscale Conversion*/

	//const int height = 800, width = 800;
	// 
	//cv::Point p1(width/2, height/2 );


	//cv::Mat img(height, width, CV_8UC3, cv::Scalar(0, 255, 0));
	//circle(img, p1, 200, cv::Scalar(255, 0, 0), cv::FILLED);
	//circle(img, p1, 100, cv::Scalar(255, 255, 255), 10, cv::LINE_AA);

	//cv::Mat gray(img.rows, img.cols, CV_8UC1);
	//for (int y = 0; y < img.rows; y++) {
	//	for (int x = 0; x < img.cols; x++) {
	//		gray.at<uchar>(y,x) = toGrey(img.at<cv::Vec3b>(y, x));
	//	}

	//}


	///*cv::imshow("Demo", img);*/
	//cv::imshow("Grey", gray);
	//cv::waitKey(0);

	//return 0;


	///////////////////////////////////////////////////////


	/* 4. Image transformation*/


	//const int height = 800, width = 800;
	//const int translationShiftX = 100, translationShiftY = 100;
	//const double scaleFactor = 0.5;
	//const double angle_deg = 45;

	//cv::Point p1(width / 2, height / 2);


	//cv::Mat img(height, width, CV_8UC3, cv::Scalar(0, 255, 0));
	//circle(img, p1, 200, cv::Scalar(255, 0, 0), cv::FILLED);
	//circle(img, p1, 100, cv::Scalar(255, 255, 255), 10, cv::LINE_AA);

	//cv::Mat src = img;


	//
	//


	//cv::Mat dst(src.rows, src.cols, src.type(), cv::Scalar(0, 0, 0)); //black picture
	//for (int y = 0; y < img.rows; y++) {
	//	for (int x = 0; x < img.cols; x++) {
	//		dst.at<cv::Vec3b>(y, x) = translation(src, y, x, translationShiftY, translationShiftX);
	//	}
	//}

	//cv::Mat scal(src.rows, src.cols, src.type(), cv::Scalar(0, 0, 0)); //black picture
	//for (int y = 0; y < img.rows; y++) {
	//	for (int x = 0; x < img.cols; x++) {
	//		scal.at<cv::Vec3b>(y, x) = scaling(src, y, x, scaleFactor);
	//	}
	//}

	//cv::Mat rot(src.rows, src.cols, src.type(), cv::Scalar(0, 0, 0)); //black picture
	//for (int y = 0; y < img.rows; y++) {
	//	for (int x = 0; x < img.cols; x++) {
	//		rot.at<cv::Vec3b>(y, x) = rotation_center(src, y, x, angle_deg);
	//	}
	//}

	//cv::imshow("Original", img);
	//cv::imshow("Translated", dst);
	//cv::imshow("Scale", scal);
	//cv::imshow("Rotate", rot);
	//cv::waitKey(0);

	//return 0;



	///////////////////////////////////////////////////////



	/* 5 Inverse Mapping */

	/* We did not do Forward mapping to begin with, therefore our current code is fine*/



	///////////////////////////////////////////////////////



	/* 6 Composite Transformations */



	//const int height = 800, width = 800;

	//
	//
	//const double angle_deg = 45;
	//const double t = angle_deg * CV_PI / 180.0;
	//const int rotationHeight = std::abs(width * sin(t) + height * cos(t));
	//const int rotationWidth = std::abs(width * cos(t) + height * sin(t));






	//cv::Point p1(width / 2, height / 2);

	//cv::Mat img(height, width, CV_8UC3, cv::Scalar(0, 255, 0));
	//circle(img, p1, 200, cv::Scalar(255, 0, 0), cv::FILLED);
	//circle(img, p1, 100, cv::Scalar(255, 255, 255), 10, cv::LINE_AA);

	//cv::Mat src = img;


	//cv::Matx33d rotation_inv = rotationMatrixInverse(src, angle_deg);
	//


	//cv::Mat rot(rotationHeight, rotationWidth, src.type(), cv::Scalar(0, 0, 0)); //black picture
	//for (int y = 0; y < rot.rows; y++) {
	//	for (int x = 0; x < rot.cols; x++) {
	//		rot.at<cv::Vec3b>(y, x) = rotation_center_via_matrix(src, rotation_inv, y, x);
	//	}
	//}


	//cv::imshow("Original", img);
	//cv::imshow("Rotated", rot);
	//cv::waitKey(0);

	//return 0;

		




	///////////////////////////////////////////////////////


	/* 7. Using OpenCV's Warp */

	const double angle_deg = 45;
	const double t = angle_deg * CV_PI / 180.0;

	const int height = 600, width = 600;


	

	cv::Point p1(width / 2, height / 2);

	cv::Mat img(height, width, CV_8UC3, cv::Scalar(0, 255, 0));




	int rotationWidth, rotationHeight;
	cv::Matx33d H = rotationMatrixForward(img, angle_deg, rotationWidth, rotationHeight);
	





	

	circle(img, p1, 200, cv::Scalar(255, 0, 0), cv::FILLED);
	circle(img, p1, 100, cv::Scalar(255, 255, 255), 10, cv::LINE_AA);


	


	cv::Mat rot;
	cv::warpPerspective(img, rot, H, cv::Size(rotationWidth, rotationHeight));


	cv::imshow("Original", img);
	cv::imshow("Rotation", rot);
	cv::waitKey(0);
	return 0;

	


	


	}