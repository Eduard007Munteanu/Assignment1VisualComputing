#include <opencv2/opencv.hpp>
#include <opencv2/features2d.hpp>
#include <iostream>
#include <list>
#include <matplot/matplot.h>
#include <opencv2/stitching/detail/blenders.hpp>




using namespace std;
using namespace cv;


struct FeaturePackage {
	cv::Mat image;
	std::vector<cv::KeyPoint> keypoints;
	cv::Mat descriptors;
};


using MatchFunc = std::function<std::vector<cv::DMatch>(cv::Mat&, cv::Mat&)>;





class IDefaultFeatureDetection {
public:
	virtual ~IDefaultFeatureDetection() = default;
	virtual FeaturePackage featureDetection(cv::Mat image, int features = 0) = 0;
	virtual int drawKeyPoints(const cv::Mat& image, std::vector<cv::KeyPoint> keypoints, const std::string& imageNumber) = 0;
	virtual std::vector<cv::DMatch> matchDescriptors(cv::Mat& descriptorFirstImage, cv::Mat& decriptorSecondImage) = 0;
	virtual std::vector<cv::DMatch> goodMatchDescriptors(cv::Mat& descriptorFirstImage, cv::Mat& descriptorSecondImage) = 0;
	virtual int drawMatchesFunction(FeaturePackage feature1, FeaturePackage feature2, const std::string& matchType) = 0;
	virtual void plotMatchHistogram(const std::vector<cv::DMatch>& matches,
		const std::string& title,
		int bins = 30) = 0;
	virtual string toString() = 0;
};



class SIFTFeatureDetection: public IDefaultFeatureDetection{
public:
	FeaturePackage featureDetection(cv::Mat image, int features = 0) { //Features to be configured

		cv::Ptr<cv::SIFT> sift = (features > 0) ? cv::SIFT::create(features)
			: cv::SIFT::create(); 

		cv::Mat gray;
		cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);

		
		// Keypoints detector counter + Descriptors
		std::vector<cv::KeyPoint> keypoints;

		cv::Mat descriptors;


		sift->detectAndCompute(gray, cv::noArray(), keypoints, descriptors);
		// Keypoints detector counter + Descriptors

		FeaturePackage pkg;
		pkg.keypoints = keypoints;
		pkg.image = image;
		pkg.descriptors = descriptors;
		return pkg;
	}

	int drawKeyPoints(const cv::Mat& image, std::vector<cv::KeyPoint> keypoints, const std::string& imageNumber ) {
		//Draw those 
		cv::Mat img_keypoints;
		cv::drawKeypoints(image, keypoints, img_keypoints);

		putText(img_keypoints, "SIFT Keypoints: " + to_string(keypoints.size()), Point(20, 40),
			FONT_HERSHEY_SIMPLEX, 1.0, Scalar(0, 0, 0), 4);

		cv::imshow(imageNumber + " keypoints", img_keypoints);
		/*cv::waitKey(0);*/


		/*cv::imwrite("sift_keypoints.jpg", img_keypoints);*/

		return 0;

	}


	std::vector<cv::DMatch> matchDescriptors(cv::Mat& descriptorFirstImage, cv::Mat& decriptorSecondImage) {
		cv::BFMatcher matcher(cv::NORM_L2);
		std::vector<cv::DMatch> matches;



		// Measure descriptor matching time
		cv::TickMeter tm;
		tm.start();



		matcher.match(descriptorFirstImage, decriptorSecondImage, matches);

		tm.stop();
		// Measure descriptor matching time


		 


		return matches;  // return number of matches (for now)
	}

	std::vector<cv::DMatch> goodMatchDescriptors(cv::Mat& descriptorFirstImage, cv::Mat& descriptorSecondImage) {


		float ratio = 0.75f; //Lowe ratio used, week 3 slides formula


		cv::BFMatcher matcher(cv::NORM_L2);

		std::vector<std::vector<cv::DMatch>> knnMatches;


		// Measure descriptor matching time
		cv::TickMeter tm;
		tm.start();

		matcher.knnMatch(descriptorFirstImage, descriptorSecondImage, knnMatches, 2);

		std::vector<cv::DMatch> goodMatches;
		goodMatches.reserve(knnMatches.size());

		for (const auto& m : knnMatches) {
			if (m.size() < 2) continue;
			const cv::DMatch& best = m[0];
			const cv::DMatch& second = m[1];

			if (best.distance < ratio * second.distance) {
				goodMatches.push_back(best);
			}
		}

		tm.stop();


		// Measure descriptor matching time





		 

		return goodMatches;


	}

	int drawMatchesFunction(FeaturePackage feature1, FeaturePackage feature2, const std::string& matchType) {

		cv::Mat outImage;

		std::vector<cv::DMatch> matches;
		if (matchType == "matchDescriptor") {
			matches = this->matchDescriptors(feature1.descriptors, feature2.descriptors);
		}
		else if (matchType == "goodMatchDescriptor") {
			matches = this->goodMatchDescriptors(feature1.descriptors, feature2.descriptors);
		}

		cv::drawMatches(feature1.image, feature1.keypoints, feature2.image, feature2.keypoints, matches, outImage);

		putText(outImage, matchType + " SIFT Matches: " + to_string(matches.size()), Point(20, 40),
			FONT_HERSHEY_SIMPLEX, 1.0, Scalar(0, 0, 0), 4);

		cv::imshow(matchType + " Matches: ", outImage);
		/*cv::waitKey(0);*/

		return 0;  //To begin with, maybe return the matches
	}

	void plotMatchHistogram(const std::vector<cv::DMatch>& matches, const std::string& title, int bins = 30) {
		if (matches.empty()) {
			std::cerr << "No matches to plot for " << title << "\n";
			return;
		}
		std::vector<double> d; d.reserve(matches.size());
		for (const auto& m : matches) d.push_back(m.distance);
		matplot::hist(d, bins);
		matplot::xlabel("Match distance");
		matplot::ylabel("Count");
		matplot::title("Histogram of " + title + " Distances");
		matplot::show();
	}

	string toString() {
		return "SIFT";
	}



};



class ORBFeatureDetection : public IDefaultFeatureDetection {
	
public:
	FeaturePackage featureDetection(cv::Mat image, int features = 0) {
		cv::Ptr<cv::ORB> orb = (features > 0) ? cv::ORB::create(features)
			: cv::ORB::create(); // default ~500
		

		cv::Mat gray;
		cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);



		// Keypoints detector counter + Descriptors
		std::vector<cv::KeyPoint> keypoints;

		cv::Mat descriptors;


		orb->detectAndCompute(gray, cv::noArray(), keypoints, descriptors);
		// Keypoints detector counter + Descriptors

		FeaturePackage pkg;
		pkg.keypoints = keypoints;
		pkg.image = image;
		pkg.descriptors = descriptors;

		 


		return pkg;
	}


	int drawKeyPoints(const cv::Mat& image, std::vector<cv::KeyPoint> keypoints, const std::string& imageNumber) {
		//Draw those 
		cv::Mat img_keypoints;
		cv::drawKeypoints(image, keypoints, img_keypoints);

		putText(img_keypoints, "ORB Keypoints: " + to_string(keypoints.size()), Point(20, 40),
			FONT_HERSHEY_SIMPLEX, 1.0, Scalar(0, 0, 0), 4);

		cv::imshow(imageNumber + "keypoints", img_keypoints);
		/*cv::waitKey(0);*/


		return 0;

	}

	

	std::vector<cv::DMatch> matchDescriptors(cv::Mat& descriptorFirstImage, cv::Mat& decriptorSecondImage) {
		cv::BFMatcher matcher(cv::NORM_HAMMING);
		std::vector<cv::DMatch> matches;

		// Measure descriptor matching time
		cv::TickMeter tm;
		tm.start();

		matcher.match(descriptorFirstImage, decriptorSecondImage, matches);

		tm.stop();

		// Measure descriptor matching time


		 


		return matches;  // return number of matches (for now)
	}

	std::vector<cv::DMatch> goodMatchDescriptors(cv::Mat& descriptorFirstImage, cv::Mat& descriptorSecondImage) {


		float ratio = 0.75f; //Lowe ratio used, week 3 slides formula


		cv::BFMatcher matcher(cv::NORM_HAMMING);

		std::vector<std::vector<cv::DMatch>> knnMatches;


		// Measure descriptor matching time
		cv::TickMeter tm;
		tm.start();

		matcher.knnMatch(descriptorFirstImage, descriptorSecondImage, knnMatches, 2);

		std::vector<cv::DMatch> goodMatches;
		goodMatches.reserve(knnMatches.size());

		for (const auto& m : knnMatches) {
			if (m.size() < 2) continue;
			const cv::DMatch& best = m[0];
			const cv::DMatch& second = m[1];

			if (best.distance < ratio * second.distance) {
				goodMatches.push_back(best);
			}
		}

		tm.stop();


		// Measure descriptor matching time



		return goodMatches;
	}

	int drawMatchesFunction(FeaturePackage feature1, FeaturePackage feature2, const std::string& matchType) {

		cv::Mat outImage;

		std::vector<cv::DMatch> matches;
		if (matchType == "matchDescriptor") {
			matches = this->matchDescriptors(feature1.descriptors, feature2.descriptors);
		}
		else if (matchType == "goodMatchDescriptor") {
			matches = this->goodMatchDescriptors(feature1.descriptors, feature2.descriptors);
		}

		cv::drawMatches(feature1.image, feature1.keypoints, feature2.image, feature2.keypoints, matches, outImage);


		putText(outImage, matchType + " ORB Matches: " + to_string(matches.size()), Point(20, 40),
			FONT_HERSHEY_SIMPLEX, 1.0, Scalar(0, 0, 0), 4);

		cv::imshow(matchType + " Matches: ", outImage);
		/*cv::waitKey(0);*/


		return 0;  //To begin with, maybe return the matches
	}


	void plotMatchHistogram(const std::vector<cv::DMatch>& matches,
		const std::string& title,
		int bins = 30) {
		if (matches.empty()) {
			std::cerr << "No matches to plot for " << title << "\n";
			return;
		}
		std::vector<double> d; d.reserve(matches.size());
		for (const auto& m : matches) d.push_back(m.distance);
		matplot::hist(d, bins);
		matplot::xlabel("Match distance");
		matplot::ylabel("Count");
		matplot::title("Histogram of " + title + " Distances");
		matplot::show();
	}

	string toString() {
		return "ORB";
	}



};




class RANSACHomographyEstimation {
	IDefaultFeatureDetection& detector; 
public:
	RANSACHomographyEstimation(IDefaultFeatureDetection& det)
		: detector(det) {}

	void homographyCalculation(FeaturePackage pkg, FeaturePackage pkg2, std::vector<cv::DMatch> matchBetweenPictures, int threshold = 3) {
		cv::TickMeter tm;
		tm.start();



		std::vector<cv::Point2f> pts1, pts2;
		for (auto& m : matchBetweenPictures) {
			pts1.push_back(pkg.keypoints[m.queryIdx].pt);
			pts2.push_back(pkg2.keypoints[m.trainIdx].pt);

		}

		cv::Mat inlierFromHomography;
		cv::Mat H = cv::findHomography(pts1, pts2, cv::RANSAC, threshold, inlierFromHomography); //matches agreeing with the homography
		tm.stop();

		int inliers = inlierFromHomography.empty() ? 0 : cv::countNonZero(inlierFromHomography);
		int total = matchBetweenPictures.size();

		float acc = total > 0 ? (100.0f * inliers / total) : 0.0f;

		 


		//Doing the stiching part using the homography:

		if (H.empty()) { std::cerr << "Homography failed\n"; return; }

		cv::Mat stitched = pkg2.image.clone();

		cv::warpPerspective(pkg.image, stitched, H, stitched.size(), cv::INTER_LINEAR, cv::BORDER_TRANSPARENT);



		cv::Mat mask(pkg.image.size(), CV_8UC1, cv::Scalar(255));
		cv::warpPerspective(mask, mask, H, stitched.size());
		cv::Mat eroded, border;
		cv::erode(mask, eroded, cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3)));
		cv::subtract(mask, eroded, border);               // border = mask - eroded(mask)
		stitched.setTo(cv::Scalar(0, 255, 255), border);



		putText(stitched, "Inliers count " + to_string(inliers), Point(20, 40),
			FONT_HERSHEY_SIMPLEX, 1.0, Scalar(0, 0, 0), 4);
		putText(stitched, "Inliers percentage acc " + to_string(acc), Point(20, 80),
			FONT_HERSHEY_SIMPLEX, 1.0, Scalar(0, 0, 0), 4);
		putText(stitched, "Runtime [ms] " + to_string(tm.getTimeMilli()), Point(20, 120),
			FONT_HERSHEY_SIMPLEX, 1.0, Scalar(0, 0, 0), 4);
		putText(stitched, "Threshold : " + to_string(threshold), Point(20, 160),
			FONT_HERSHEY_SIMPLEX, 1.0, Scalar(0, 0, 0), 4);
		

		


		cv::imshow("Very simple stitch for " + detector.toString() + " with " + to_string(threshold), stitched);



		

		
	}


	std::tuple<cv::Mat, cv::Mat> findInliersAndHomography(FeaturePackage pkg, FeaturePackage pkg2, std::vector<cv::DMatch> matchBetweenPictures, int threshold = 3) {
		std::vector<cv::Point2f> pts1, pts2;
		for (auto& m : matchBetweenPictures) {
			pts1.push_back(pkg.keypoints[m.queryIdx].pt);
			pts2.push_back(pkg2.keypoints[m.trainIdx].pt);

		}

		cv::Mat inlierFromHomography;
		cv::Mat H = cv::findHomography(pts1, pts2, cv::RANSAC, threshold, inlierFromHomography); //matches agreeing with the homography



		

		return { inlierFromHomography, H };

	}


	void panoramaStiching(FeaturePackage pkg, FeaturePackage pkg2, std::vector<cv::DMatch> matchBetweenPictures, string blendType,  int threshold = 3) {
		
		std::vector<cv::Point2f> pts1, pts2;
		for (auto& m : matchBetweenPictures) {
			pts1.push_back(pkg.keypoints[m.queryIdx].pt);
			pts2.push_back(pkg2.keypoints[m.trainIdx].pt);

		}

		cv::Mat inlierFromHomography;
		cv::Mat H = cv::findHomography(pts1, pts2, cv::RANSAC, threshold, inlierFromHomography); //matches agreeing with the homography
		

		int inliers = inlierFromHomography.empty() ? 0 : cv::countNonZero(inlierFromHomography);
		int total = matchBetweenPictures.size();

		float acc = total > 0 ? (100.0f * inliers / total) : 0.0f;

		

		//Doing the panorama stiching here:

		if (H.empty()) { std::cerr << "Homography estimation failed.\n"; return; }

		// 1) Corners of img1 (pkg.image) and project them with H into img2 coords
		std::vector<cv::Point2f> c1 = {
			{0,0}, {float(pkg.image.cols),0},
			{float(pkg.image.cols), float(pkg.image.rows)},
			{0, float(pkg.image.rows)}
		};
		std::vector<cv::Point2f> c1_in_2;
		cv::perspectiveTransform(c1, c1_in_2, H);

		// 2) Add img2 corners (in its own coords)
		std::vector<cv::Point2f> c2 = {
			{0,0}, {float(pkg2.image.cols),0},
			{float(pkg2.image.cols), float(pkg2.image.rows)},
			{0, float(pkg2.image.rows)}
		};

		// 3) Bounding box over both sets
		std::vector<cv::Point2f> all = c1_in_2; all.insert(all.end(), c2.begin(), c2.end());
		auto minx = std::min_element(all.begin(), all.end(), [](auto& a, auto& b) {return a.x < b.x; })->x;
		auto miny = std::min_element(all.begin(), all.end(), [](auto& a, auto& b) {return a.y < b.y; })->y;
		auto maxx = std::max_element(all.begin(), all.end(), [](auto& a, auto& b) {return a.x < b.x; })->x;
		auto maxy = std::max_element(all.begin(), all.end(), [](auto& a, auto& b) {return a.y < b.y; })->y;

		// 4) Translation so everything is in positive coordinates
		double tx = -double(minx), ty = -double(miny);
		cv::Mat T = (cv::Mat_<double>(3, 3) << 1, 0, tx, 0, 1, ty, 0, 0, 1);

		// 5) Canvas size
		cv::Size pano_size(
			int(std::ceil(maxx - minx)),
			int(std::ceil(maxy - miny))
		);

		
		
		cv::Rect roi(int(std::round(tx)), int(std::round(ty)), pkg2.image.cols, pkg2.image.rows);
		



		cv::Mat pano = (blendType == "featheringOverlay")
			? featheringOverlay(pano_size, pkg, pkg2, tx, ty, T, H, 0.01f)
			: simpleOverlay(pano_size, pkg, pkg2, T, H, roi);
		
	
		cv::imshow("Panorama with " + blendType, pano);
		cv::waitKey(0);

	}


	cv::Mat simpleOverlay(cv::Size pano_size, FeaturePackage pkg, FeaturePackage pkg2, cv::Mat T, cv::Mat H, cv::Rect roi) {
		cv::Mat pano(pano_size, pkg2.image.type(), cv::Scalar::all(0));
		cv::warpPerspective(pkg.image, pano, T * H, pano_size,
			cv::INTER_LINEAR, cv::BORDER_TRANSPARENT);
		roi &= cv::Rect(0, 0, pano_size.width, pano_size.height);
		if (roi.area()) pkg2.image(cv::Rect(0, 0, roi.width, roi.height)).copyTo(pano(roi));
		return pano;

	}

	cv::Mat featheringOverlay(cv::Size pano_size, FeaturePackage pkg, FeaturePackage pkg2, float tx, float ty, cv::Mat T, cv::Mat H, double sharpness = 0.02f) {
		auto blender = cv::makePtr<cv::detail::FeatherBlender>();
		blender->setSharpness(sharpness); 
		blender->prepare(cv::Rect(0, 0, pano_size.width, pano_size.height));

		cv::Mat im1_on, m1_on;
		cv::warpPerspective(pkg.image, im1_on, T * H, pano_size, cv::INTER_LINEAR, cv::BORDER_TRANSPARENT);
		cv::warpPerspective(cv::Mat(pkg.image.size(), CV_8UC1, cv::Scalar(255)), m1_on, T * H, pano_size,
			cv::INTER_NEAREST, cv::BORDER_CONSTANT, 0);

		cv::Mat im2_on = cv::Mat::zeros(pano_size, pkg2.image.type());
		cv::Mat m2_on = cv::Mat::zeros(pano_size, CV_8UC1);
		cv::Rect roi((int)std::lround(tx), (int)std::lround(ty), pkg2.image.cols, pkg2.image.rows);
		roi &= cv::Rect(0, 0, pano_size.width, pano_size.height);
		if (roi.area()) {
			pkg2.image(cv::Rect(0, 0, roi.width, roi.height)).copyTo(im2_on(roi));
			m2_on(roi).setTo(255);
		}

		cv::Mat r, rm, a, b;
		im1_on.convertTo(a, CV_16S);
		im2_on.convertTo(b, CV_16S);
		blender->feed(a, m1_on, cv::Point(0, 0));
		blender->feed(b, m2_on, cv::Point(0, 0));
		blender->blend(r, rm);
		if (r.type() != pkg.image.type()) r.convertTo(r, pkg.image.type());
		return r;
	}










	void tests(FeaturePackage pkg, FeaturePackage pkg2, std::vector<cv::DMatch> matchBetweenPictures, std::list<int> thresholdList ) {
		for (int threshold : thresholdList) {
			homographyCalculation(pkg, pkg2, matchBetweenPictures, threshold);
		}
		cv::waitKey(0);
	}


	void panoramaSingleTest(FeaturePackage pkg, FeaturePackage pkg2,  std::vector<cv::DMatch> matchBetweenPictures) {
		panoramaStiching(pkg, pkg2, matchBetweenPictures, "simpleOverlay", 3);
		panoramaStiching(pkg, pkg2, matchBetweenPictures, "featheringOverlay", 3);
	}

};



struct MatchMetrics {
	double minKeypoints;
	double matchQuality;       
	double goodMatchSelection; 
	cv::Mat inlier;
	cv::Mat H;
	std::vector<cv::Point2f> pts1;
	std::vector<cv::Point2f> pts2;
	int threshold;
};


class ExperimentalAnalysis {
	std::vector<MatchMetrics> matchMetrics;
public:

	void addMatchMetric(int keypointsImage1, int keypointsImage2, int rawMatches, int goodMatches, int inliers, cv::Mat& inlier, cv::Mat& H, std::vector<cv::Point2f>& pts1, std::vector<cv::Point2f>& pts2, int threshold) {
		MatchMetrics matchMetric = calculations(keypointsImage1,keypointsImage2,rawMatches,goodMatches,inliers, inlier, H, pts1, pts2, threshold);
		matchMetrics.push_back(matchMetric);
	}


	MatchMetrics calculations(int keypointsImage1, int keypointsImage2, int rawMatches, int goodMatches, int inliers, cv::Mat& inlier, cv::Mat& H, std::vector<cv::Point2f>& pts1, std::vector<cv::Point2f>& pts2, int threshold) {
		double minKeyPoints = min(keypointsImage1, keypointsImage2);
		double matchQuality = static_cast<double>(inliers) / goodMatches;
		double goodMatchSelection = static_cast<double>(goodMatches) / rawMatches;

		return { minKeyPoints, matchQuality, goodMatchSelection, inlier.clone(), H.clone(), pts1, pts2, threshold};

	};

	double panoAlignMedianErrorPx(const std::vector<cv::Point2f>& pts1, const std::vector<cv::Point2f>& pts2, const cv::Mat& H, const cv::Mat& inlier) {  //panorama alignment error
		cv::Mat Hi = H.inv();
		std::vector<cv::Point2f> p1to2, p2to1;
		cv::perspectiveTransform(pts1, p1to2, H);
		cv::perspectiveTransform(pts2, p2to1, Hi);

		cv::Mat1b mask1d = inlier.empty() ? cv::Mat1b()
			: inlier.reshape(1, (int)inlier.total());

		std::vector<double> errs;
		errs.reserve(pts1.size());

		for (size_t i = 0; i < pts1.size(); ++i) {
			/*if (!inlier.empty() && !inlier.at<uchar>(i)) continue;*/
			if (!mask1d.empty() && !mask1d((int)i)) continue;
			double ef = cv::norm(pts2[i] - p1to2[i]);
			double eb = cv::norm(pts1[i] - p2to1[i]);
			errs.push_back(0.5 * (ef + eb));
		}

		return median(errs);


	}

	double median(std::vector<double> v) {
		std::sort(v.begin(), v.end());
		const size_t n = v.size();
		return (n & 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
	}



	void thresholdPanoramaAlignmentError() {
		std::vector<double> threshold, panoramaAlignmentError;
		threshold.reserve(matchMetrics.size());
		panoramaAlignmentError.reserve(matchMetrics.size());



		for (const auto& matchMetric : matchMetrics) {
			threshold.push_back(matchMetric.threshold);
			panoramaAlignmentError.push_back(panoAlignMedianErrorPx(matchMetric.pts1, matchMetric.pts2, matchMetric.H, matchMetric.inlier));
		};

		matplot::plot(threshold, panoramaAlignmentError, "-o");
		matplot::xlabel("Threshold");
		matplot::ylabel("Panorama Alignment Error");
		matplot::grid(matplot::on);
		matplot::show();
	}


	void KeyCountAndMatchQuality() {
		std::vector<double> keyPoints, matchQuality;
		keyPoints.reserve(matchMetrics.size());
		matchQuality.reserve(matchMetrics.size());

		

		for (const auto& matchMetric: matchMetrics) {
			keyPoints.push_back(matchMetric.minKeypoints);
			matchQuality.push_back(matchMetric.matchQuality);
		};

		

		matplot::plot(keyPoints, matchQuality, "-o");
		matplot::xlabel("Min keypoints");
		matplot::ylabel("matchQuality: inliers / goodMatches");
		matplot::grid(matplot::on);
		matplot::show();


		
	};



	void flushMatchMetrics() {
		matchMetrics.clear();
	}
};







void runFeatureAnalysis(
	std::unique_ptr<IDefaultFeatureDetection>& detector,
	std::unique_ptr<RANSACHomographyEstimation>& ransac,
	const cv::Mat& img,
	const cv::Mat& img2,
	int numberOfKeypoints,
	int threshold, 
	std::unique_ptr<ExperimentalAnalysis>& experimentalAnalysis)
{
	
	FeaturePackage pkg1, pkg2;

	if (numberOfKeypoints != 0) {
		pkg1 = detector->featureDetection(img, numberOfKeypoints);
		pkg2 = detector->featureDetection(img2, numberOfKeypoints);
	}
	else {
		pkg1 = detector->featureDetection(img);
		pkg2 = detector->featureDetection(img2);
	}
	

	
	std::vector<cv::DMatch> matches = detector->matchDescriptors(pkg1.descriptors, pkg2.descriptors);
	std::vector<cv::DMatch> goodMatches = detector->goodMatchDescriptors(pkg1.descriptors, pkg2.descriptors);

	
	std::vector<cv::Point2f> pts1, pts2;
	for (auto& m : goodMatches) {
		pts1.push_back(pkg1.keypoints[m.queryIdx].pt);
		pts2.push_back(pkg2.keypoints[m.trainIdx].pt);

	}


	std::tuple<cv::Mat, cv::Mat> result = ransac->findInliersAndHomography(pkg1, pkg2, goodMatches, threshold);
	cv::Mat inliers = std::get<0>(result);
	cv::Mat H = std::get<1>(result);


	

	
	int keyPoints1Count = pkg1.keypoints.size();
	int keyPoints2Count = pkg2.keypoints.size();
	int matchSize = matches.size();
	int goodMatchSize = goodMatches.size();
	int inliersSize = inliers.empty() ? 0 : cv::countNonZero(inliers);

	
	/*std::cout << "Found " << keyPoints1Count << " keypoints picture 1\n";
	std::cout << "Found " << keyPoints2Count << " keypoints picture 2\n";
	std::cout << "Found " << matchSize << " matches\n";
	std::cout << "Found " << goodMatchSize << " good matches\n";
	std::cout << "Found " << inliersSize << " inliers\n";*/

	experimentalAnalysis->addMatchMetric(keyPoints1Count, keyPoints2Count, matchSize, goodMatchSize, inliersSize, inliers, H, pts1, pts2, threshold);
}




int main() {



	//Detecting features of a specific image

	cv::Mat img = cv::imread("CaptureOut1.PNG");
	cv::Mat img2 = cv::imread("CaptureOut2.PNG");
	cv::Mat img3 = cv::imread("CaptureOut3.PNG");
	cv::Mat imgIN1 = cv::imread("CaptureInBro1.PNG");
	cv::Mat imgIN2 = cv::imread("CaptureInBro2.PNG");
	cv::Mat imgIN3 = cv::imread("CaptureInBro3.PNG");
	cv::Mat imgSchool1 = cv::imread("CaptureInHey1.PNG");
	cv::Mat imgSchool2 = cv::imread("CaptureInHey2.PNG");
	cv::Mat imgSchool3 = cv::imread("CaptureInHey3.PNG");



	std::unique_ptr<IDefaultFeatureDetection> siftDetector = std::make_unique<SIFTFeatureDetection>();

	/*FeaturePackage pkg = siftDetector->featureDetection(img);
	FeaturePackage pkg2 = siftDetector->featureDetection(img2);*/



	//Now is time for matching


	/*std::vector<cv::DMatch> matches = siftDetector->matchDescriptors(pkg.descriptors, pkg2.descriptors);
	std::vector<cv::DMatch> goodMatches = siftDetector->goodMatchDescriptors(pkg.descriptors, pkg2.descriptors);



	siftDetector->drawKeyPoints(pkg.image, pkg.keypoints, " image1");
	siftDetector->drawKeyPoints(pkg2.image, pkg2.keypoints, "image2");

	
	siftDetector->drawMatchesFunction(pkg, pkg2, "matchDescriptor");
	siftDetector->drawMatchesFunction(pkg, pkg2, "goodMatchDescriptor");


	cv::waitKey(0);

	siftDetector->plotMatchHistogram(matches, "SIFT Default Matches");
	siftDetector->plotMatchHistogram(goodMatches, "SIFT Good matches");*/

	



	std::unique_ptr<IDefaultFeatureDetection> ORBDetector = std::make_unique<ORBFeatureDetection>();

	/*FeaturePackage pkgORB = ORBDetector->featureDetection(img);
	FeaturePackage pkgORB2 = ORBDetector->featureDetection(img2);

	std::vector<cv::DMatch> ORBmatches = ORBDetector->matchDescriptors(pkgORB.descriptors, pkgORB2.descriptors);
	std::vector<cv::DMatch> ORBgoodMatches = ORBDetector->goodMatchDescriptors(pkgORB.descriptors, pkgORB2.descriptors);

	ORBDetector->drawKeyPoints(pkgORB.image, pkgORB.keypoints, "image1");
	ORBDetector->drawKeyPoints(pkgORB2.image, pkgORB2.keypoints, "image2");

	
	ORBDetector->drawMatchesFunction(pkgORB, pkgORB2, "matchDescriptor");
	ORBDetector->drawMatchesFunction(pkgORB, pkgORB2, "goodMatchDescriptor");



	cv::waitKey(0);

	ORBDetector->plotMatchHistogram(ORBmatches, "ORB Default Matches");
	ORBDetector->plotMatchHistogram(ORBgoodMatches, "ORB Good matches");*/

	


	//RANSAC with SIFT
	std::unique_ptr<RANSACHomographyEstimation> ransac = std::make_unique<RANSACHomographyEstimation>(*siftDetector);
	/*std::list<int> thresholdList = { 1, 3, 5, 7, 10, 13, 20, 30, 35};


	ransac->tests(pkg, pkg2, goodMatches, thresholdList);

	ransac->panoramaSingleTest(pkg, pkg2, goodMatches);*/





	//Experimental part:


	//USING ORB

	std::unique_ptr<ExperimentalAnalysis> experimentalAnalysis = std::make_unique<ExperimentalAnalysis>();

	std::list<int> detectionKeypointsDefault = { 250, 500, 750, 1000, 1500, 2000, 2500, 3000 };
	std::list<int> detectionThreshold = { 1,3,5,7,10,15,20,30 };


	for (int orbKeyPoints : detectionKeypointsDefault) {
		runFeatureAnalysis(ORBDetector, ransac, img, img2, orbKeyPoints, 3, experimentalAnalysis);

	}

	experimentalAnalysis->KeyCountAndMatchQuality();

	experimentalAnalysis->flushMatchMetrics();

	for (int siftKeyPoints : detectionKeypointsDefault) {
		runFeatureAnalysis(siftDetector, ransac, img, img2, siftKeyPoints, 3, experimentalAnalysis);
	}

	experimentalAnalysis->KeyCountAndMatchQuality();

	experimentalAnalysis->flushMatchMetrics();

	for (int siftThreshold : detectionThreshold) {
		runFeatureAnalysis(ORBDetector, ransac, img, img2, 0, siftThreshold, experimentalAnalysis);
	}

	experimentalAnalysis->thresholdPanoramaAlignmentError();



	






	return 0;

}